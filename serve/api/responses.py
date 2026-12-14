"""OpenAI's Responses API (POST /v1/responses), stateless, on the chat path.

A request becomes the chat path's template messages and tools; Service.run's events come back as Responses items and
typed SSE events.
  * Stateless: the client resends the whole conversation in `input` (`store: false`). Nothing is kept between
    requests, so a response id cannot be continued: `previous_response_id`, `conversation` and `background` are
    refused (400, `unsupported_parameter`), stored prompt templates too, and `GET /v1/responses/{id}` and the
    `/cancel` route are a 404 (`not_found`) naming the stateless contract. A `store: true` is not refused (OpenAI's
    SDKs send `store: false`; a client that asks is served the answer it wants and just cannot retrieve it later).
  * Leading `instructions`/`developer` messages merge into one system message so the cache prefix is stable.
  * Function, `namespace` and `custom` tools are supported; hosted tools are dropped; `additional_tools` items,
    the tool declarations Codex replays from a session's history, are skipped.
  * Foreign compaction items are skipped. Visible history before and after them is retained.
    If no readable conversation remains, the request is refused.
  * Thinking returns as `reasoning_text` (no summaries) and, on request, as an opaque `encrypted_content` (base64,
    not encrypted); either form sent back is restored into the prompt.
  * Event order: response.created, response.in_progress, output_item.added, deltas, done events,
    output_item.done, then response.completed / incomplete / failed.

Based on a contribution by CC-David-CC (item/event assembler, namespace tools, tool-result ordering).
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass

from serve.api.logprobs import MAX_TOP as MAX_TOP_LOGPROBS, REQUEST_KEY as LOGPROBS_KEY
from serve.api.structured import validated_json
from serve.frontend import IMAGE_PARTS, VIDEO_PARTS, Event, _late_system_to_user, _parts_of, effort_kwargs, stable_tool_order

ENCRYPTED_PREFIX = "basalt.r1:"                   # our own reasoning replay strings; others' are ignored
COMPACTION_ITEMS = ("compaction", "context_compaction")
CLIENT_TOOL_SEARCH = "tool_search"
HOSTED_TOOLS = ("web_search", "web_search_preview", "file_search", "computer_use_preview", "computer_use",
                "code_interpreter", "image_generation", "local_shell", "mcp", "tool_search")


class ResponsesError(ValueError):
    """A request error in the Responses format: {"error": {"message", "type", "param", "code"}}."""

    def __init__(self, message, param=None, code=None, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.param, self.code, self.status, self.kind = param, code, status, kind

    def body(self):
        return error_body(str(self), self.kind, self.param, self.code)


def error_body(message, kind="invalid_request_error", param=None, code=None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


# ------------------------------------------------------------------------------------------------ request -> chat
def _content(content, param):
    """A message's (or a tool output's) content -> the template's form: a string, or text and image parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesError("expected a string or an array of content parts", param)
    parts = []
    for j, part in enumerate(content):
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}[{j}]")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ResponsesError("text must be a string", f"{param}[{j}].text")
            parts.append({"type": "text", "text": text or ""})
        elif kind == "refusal":
            refusal = part.get("refusal")
            if refusal is not None and not isinstance(refusal, str):
                raise ResponsesError("refusal must be a string", f"{param}[{j}].refusal")
            parts.append({"type": "text", "text": refusal or ""})
        elif kind == "input_file":
            if not (part.get("file_data") or part.get("file_url")):
                field = "file_id" if part.get("file_id") else "file_data"
                raise ResponsesError("only files given as file_data (a data: URL with the file's bytes) or file_url "
                                     "are read; this server keeps no files", f"{param}[{j}].{field}",
                                     "unsupported_parameter")
            parts.append(part)
        elif kind in IMAGE_PARTS:
            img = part.get("image_url")
            ok = (isinstance(img, str) and bool(img)) or (
                isinstance(img, dict) and isinstance(img.get("url"), str) and bool(img["url"]))
            if not ok:
                print("[server] error: an image part has no image_url", flush=True)
                raise ResponsesError("only images given as image_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({"type": "input_image", "image_url": img})
        elif kind in VIDEO_PARTS:
            if not isinstance(part.get("video_url"), str) or not part["video_url"]:
                raise ResponsesError("only videos given as video_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({**{k: part[k] for k in ("fps", "max_frames") if k in part},
                          "type": "input_video", "video_url": part["video_url"]})
        else:
            raise ResponsesError(f"content parts of type {kind!r} are not supported (text, images, videos and files are)",
                                 f"{param}[{j}].type", "unsupported_parameter")
    return _parts_of(parts)


def _reasoning_text(item, param) -> str:
    """The thinking of a reasoning item: reasoning_text content, else our own encrypted_content."""
    content = item.get("content")
    if content is not None and not isinstance(content, list):
        raise ResponsesError("reasoning content must be an array", param + ".content")
    texts = []
    for j, p in enumerate(content or []):
        if isinstance(p, dict) and p.get("type") in ("reasoning_text", "text"):
            text = p.get("text")
            if text is not None and not isinstance(text, str):
                raise ResponsesError("reasoning text must be a string", f"{param}.content[{j}].text")
            texts.append(text or "")
    if texts:
        return "".join(texts)
    enc = item.get("encrypted_content")
    if isinstance(enc, str) and enc.startswith(ENCRYPTED_PREFIX):
        try:
            payload = json.loads(base64.b64decode(enc[len(ENCRYPTED_PREFIX):], validate=True).decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ValueError("not a reasoning payload")
            return payload["text"]
        except (ValueError, KeyError, TypeError, UnicodeError):
            raise ResponsesError("this reasoning item's encrypted_content is damaged", param + ".encrypted_content",
                                 "invalid_encrypted_content") from None
    return ""


def _agent_content(item, param):
    """Replay readable inter-agent context in a chat template's user role."""
    for field in ("author", "recipient"):
        if not isinstance(item.get(field), str) or not item[field]:
            raise ResponsesError(f"agent_message needs a {field}", f"{param}.{field}")
    content = item.get("content")
    if not isinstance(content, list):
        raise ResponsesError("agent_message content must be an array", param + ".content")
    # A hosted model's private payload is opaque to a local model. Keep any readable parts beside it.
    parts = [{"type": "text", "text": "\n[Encrypted agent content unavailable locally.]\n"}
             if isinstance(part, dict) and part.get("type") == "encrypted_content" else part
             for part in content]
    message = _content(parts, param + ".content")
    sender = json.dumps(item["author"], ensure_ascii=False)
    recipient = json.dumps(item["recipient"], ensure_ascii=False)
    header = f"Agent message from {sender} to {recipient}:\n"
    return header + message if isinstance(message, str) else [{"type": "text", "text": header}, *message]


def _arguments(raw, param) -> dict:
    """A function_call's arguments as the mapping the template renders; non-object arguments are kept as text."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ResponsesError("function_call arguments must be a JSON string", param)
    try:
        value = json.loads(raw)
    except ValueError:
        return {"arguments": raw}
    return value if isinstance(value, dict) else {"arguments": value}


def _tool_output(item, param):
    out = item.get("output")
    if isinstance(out, dict):
        if out.get("type") in IMAGE_PARTS or out.get("type") == "input_file":
            return _content([out], param + ".output")
        return json.dumps(out, ensure_ascii=False)   # some clients send a JSON result as an object
    return out if isinstance(out, str) else _content(out, param + ".output")


def _leading_tool_items(items) -> list[int]:
    """Initial declarations belong to the template header; later discovery stays in place."""
    leading = []
    for i, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict):
            break
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "additional_tools":
            leading.append(i)
        elif kind != "message" or item.get("role") not in ("system", "developer"):
            break
    return leading


def _input_items(items):
    return [{"type": "message", "role": "user", "content": items}] if isinstance(items, str) else items


def _without_leading_tools(items, leading):
    return [item for i, item in enumerate(items) if i not in leading] if leading else items


def review_history(req: dict) -> bool:
    """DSH appends user entries to a review transcript, reusing the parent chat's cache key."""
    items = req.get("input")
    if req.get("tools") or not isinstance(items, list) or len(items) < 2:
        return False
    head = items[0]
    if not isinstance(head, dict) or head.get("role") != "developer" or head.get("type", "message") != "message":
        return False
    policy = head.get("content")
    if not isinstance(policy, str) or not policy.startswith(("REVIEW_POLICY\n", "REVIEW_POLICY\r\n")):
        return False
    return all(isinstance(item, dict) and item.get("type", "message") == "message" and item.get("role") == "user"
               for item in items[1:])


def input_messages(req: dict, tool_updates=()) -> list[dict]:
    """`instructions` + `input` -> the chat template's messages."""
    messages = []
    instructions = req.get("instructions")
    if instructions not in (None, ""):
        messages.append({"role": "system", "content": _content(instructions, "instructions")
                         if not isinstance(instructions, str) else instructions})
    items = _input_items(req.get("input"))
    if items is None:
        raise ResponsesError("input is required: a string or an array of input items", "input", "missing_required_parameter")
    if not isinstance(items, list):
        raise ResponsesError("input must be a string or an array of input items", "input")
    leading_tools = set(_leading_tool_items(items))
    if tool_updates:
        items = _without_leading_tools(items, leading_tools)
        leading_tools.clear()
        replay, start = [], 0
        for position, item in tool_updates:
            replay.extend(items[start:position])
            replay.append(item)
            start = position
        items = replay + items[start:]
    thinking = []                                    # reasoning waiting for the assistant turn it belongs to
    open_turn = None                                 # the assistant message the next function_call joins
    skipped_compaction = False

    def turn(content=""):
        nonlocal open_turn
        open_turn = {"role": "assistant", "content": content}
        if thinking:
            open_turn["reasoning_content"] = "".join(thinking)
            thinking.clear()
        messages.append(open_turn)
        return open_turn

    for i, item in enumerate(items):
        param = f"input[{i}]"
        if not isinstance(item, dict):
            raise ResponsesError("expected an input item object", param)
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "message":
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ResponsesError(f"unknown message role {role!r}", param + ".role")
            content = _content(item.get("content"), param + ".content")
            if role == "assistant":
                turn(content)
            else:
                open_turn = None
                thinking.clear()
                messages.append({"role": "system" if role == "developer" else role, "content": content})
        elif kind == "agent_message":
            messages.append({"role": "user", "content": _agent_content(item, param)})
            open_turn = None
            thinking.clear()
        elif kind == "reasoning":
            text = _reasoning_text(item, param)
            if text:
                if open_turn is not None and (open_turn.get("tool_calls") or open_turn["content"]):
                    open_turn = None                 # thinking starts a new model turn
                thinking.append(text)
        elif kind in ("function_call", "custom_tool_call"):
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise ResponsesError("a function_call needs a name", param + ".name")
            ns = item.get("namespace")
            if ns is not None and not isinstance(ns, str):
                raise ResponsesError("namespace must be a string", param + ".namespace")
            if ns:
                name = f"{ns}.{name}"
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            if kind == "function_call":
                args = _arguments(item.get("arguments"), param + ".arguments")
            else:
                args = {"input": item.get("input") if isinstance(item.get("input"), str) else ""}
            target = open_turn if open_turn is not None and not thinking else turn()
            target.setdefault("tool_calls", []).append({"function": {"name": name, "arguments": args},
                                                        "_call_id": call_id})
        elif kind in ("function_call_output", "custom_tool_call_output"):
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            messages.append({"role": "tool", "content": _tool_output(item, param), "_call_id": call_id})
            open_turn = None
            thinking.clear()
        elif kind == "tool_search_call":
            # Codex's tool discovery, sent back with the rest of the conversation: the model made it as the plain
            # function `tool_search`, so it goes back as one
            if item.get("execution") not in (None, "client"):
                raise ResponsesError("only the client can run tool_search", param + ".execution")
            target = open_turn if open_turn is not None and not thinking else turn()
            target.setdefault("tool_calls", []).append({
                "function": {"name": CLIENT_TOOL_SEARCH,
                             "arguments": _arguments(item.get("arguments"), param + ".arguments")},
                "_call_id": item.get("call_id")})
        elif kind == "tool_search_output":
            # what the search found: the tools, as the tool message a function_call_output becomes
            if item.get("execution") not in (None, "client"):
                raise ResponsesError("only the client can run tool_search", param + ".execution")
            found = item.get("tools")
            messages.append({"role": "tool", "content": json.dumps(found if isinstance(found, list) else [],
                                                                   ensure_ascii=False),
                             "_call_id": item.get("call_id")})
            open_turn = None
            thinking.clear()
        elif kind == "additional_tools":
            # Codex prepends these before developer instructions after compaction.
            # template_kwargs renders them as native tools, without demoting those instructions.
            # An identified history item is metadata. Render new catalog revisions at their saved turn instead.
            if i in leading_tools or item.get("id"):
                continue
            found = item.get("tools")
            retired = item.get("_retired_tools", ())
            if isinstance(found, list) and (found or retired):
                note = "Additional callable tools (call namespaced tools as namespace.name):"
                if item.get("_catalog_update"):
                    note += " Use these definitions in place of earlier declarations with the same name."
                    if retired:
                        note += " No longer available: " + json.dumps(retired, ensure_ascii=False) + "."
                messages.append({"role": "user", "content": note + "\n" + json.dumps(found, ensure_ascii=False)})
                open_turn = None
                thinking.clear()
        elif kind == "item_reference":
            raise ResponsesError("item references need stored responses, and this server keeps none: send the items "
                                 "themselves", param, "unsupported_parameter")
        elif kind in COMPACTION_ITEMS:
            skipped_compaction = True
            open_turn = None
            thinking.clear()
        else:
            raise ResponsesError(f"input items of type {kind!r} are not supported", param + ".type",
                                 "unsupported_parameter")
    if skipped_compaction and not any(m["role"] != "system" and (m["content"] or m.get("tool_calls"))
                                      for m in messages):
        raise ResponsesError("no conversation remains after skipping unreadable compaction history; "
                             "resend readable history or send a new message", "input", "unsupported_parameter")
    _order_tool_results(messages)
    # leading system/developer messages merge into one system message; later ones become user messages
    lead = 0
    while lead < len(messages) and messages[lead]["role"] == "system" and isinstance(messages[lead]["content"], str):
        lead += 1
    if lead > 1:
        messages[:lead] = [{"role": "system", "content": "\n\n".join(m["content"] for m in messages[:lead])}]
    return _late_system_to_user(messages)


def _order_tool_results(messages):
    """Reorder each run of tool messages to match the preceding assistant turn's calls, then drop the private ids."""
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        order = [c.get("_call_id") for c in prev.get("tool_calls") or []]
        rank = {cid: k for k, cid in enumerate(order) if isinstance(cid, str) and cid}
        messages[i:j] = sorted(
            messages[i:j],
            key=lambda m: rank.get(m.get("_call_id"), len(order)) if isinstance(m.get("_call_id"), str) else len(order),
        )
        i = j
    for m in messages:
        m.pop("_call_id", None)
        for c in m.get("tool_calls") or []:
            c.pop("_call_id", None)


def request_tools(req: dict):
    """-> (template tools or None, {template name: (namespace, name, kind)}, names of hosted tools left out)."""
    tools, names, skipped = [], {}, []
    given = req.get("tools") or []
    if not isinstance(given, list):
        raise ResponsesError("tools must be an array", "tools")

    extra = [t for item in (req.get("input") if isinstance(req.get("input"), list) else [])
             if isinstance(item, dict) and item.get("type") in ("additional_tools", "tool_search_output")
             and isinstance(item.get("tools"), list) for t in item["tools"]]
    given = list(given) + extra

    def add(tool, param, namespace=None, ns_description=""):
        kind = tool.get("type")
        name = tool.get("name")
        if kind == "tool_search":
            name = CLIENT_TOOL_SEARCH
        if not isinstance(name, str) or not name:
            raise ResponsesError("a tool needs a name", param + ".name")
        flat = f"{namespace}.{name}" if namespace else name
        description = tool.get("description")
        if description is not None and not isinstance(description, str):
            raise ResponsesError("tool description must be a string", param + ".description")
        description = description or ""
        if ns_description:
            description = ns_description + ("\n\n" + description if description else "")
        if kind in ("function", "tool_search"):
            params = tool.get("parameters")
            if params is not None and not isinstance(params, dict):
                raise ResponsesError(f'tool "{name}": "parameters" must be an object (its JSON schema)',
                                     param + ".parameters")
            params = params or {"type": "object", "properties": {}}
        else:                                        # custom: free-form text, maybe in a grammar the model reads
            fmt = tool.get("format") or {}
            if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
                syntax = fmt.get("syntax", "")
                defn = fmt["definition"]
                if not isinstance(defn, str) or (syntax is not None and not isinstance(syntax, str)):
                    raise ResponsesError("custom tool grammar definition and syntax must be strings", param + ".format")
                description += f"\n\nThe input must follow this {syntax or ''} grammar:\n{defn}"
            params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
                      "required": ["input"]}
        tools.append({"name": flat, "description": description, "parameters": params})
        names[flat] = (namespace, name, kind)
        if namespace:
            names.setdefault(f"{namespace}__{name}", (namespace, name, kind))

    for i, tool in enumerate(given):
        param = f"tools[{i}]"
        if not isinstance(tool, dict):
            raise ResponsesError("expected a tool object", param)
        kind = tool.get("type")
        if kind in ("function", "custom"):
            add(tool, param)
        elif kind == "tool_search":
            if tool.get("execution") not in (None, "client"):
                skipped.append(kind)
            elif CLIENT_TOOL_SEARCH not in names:
                add(tool, param)
        elif kind == "namespace":
            ns_name = tool.get("name")
            if not isinstance(ns_name, str) or not ns_name:
                raise ResponsesError("a namespace needs a name", param + ".name")
            ns_desc = tool.get("description")
            if ns_desc is not None and not isinstance(ns_desc, str):
                raise ResponsesError("namespace description must be a string", param + ".description")
            ns_tools = tool.get("tools")
            if ns_tools is not None and not isinstance(ns_tools, list):
                raise ResponsesError("namespace tools must be an array", param + ".tools")
            for j, member in enumerate(ns_tools or []):
                if not isinstance(member, dict) or member.get("type", "function") not in ("function", "custom"):
                    raise ResponsesError("a namespace holds function tools", f"{param}.tools[{j}]")
                add({"type": "function", **member}, f"{param}.tools[{j}]", ns_name, ns_desc or "")
        elif kind in HOSTED_TOOLS or isinstance(kind, str):
            skipped.append(kind)                     # the model cannot run OpenAI's hosted tools: left out
        else:
            raise ResponsesError("a tool needs a type", param + ".type")
    short_names = {}
    for tool in tools:
        target = names[tool["name"]]
        short_names.setdefault(target[1], set()).add(target)
    for name, targets in short_names.items():
        if len(targets) == 1:                         # a model may omit an unambiguous namespace
            names.setdefault(name, next(iter(targets)))
    choice = req.get("tool_choice")
    if choice == "none":
        return None, names, skipped
    return (stable_tool_order(tools, lambda t: t["name"]) if tools else None), names, skipped


def allowed_tool_choice(choice, tools, names):
    """Resolve a Responses allowlist against the tools this server can offer."""
    if not isinstance(choice, dict) or choice.get("type") != "allowed_tools":
        return tools, choice
    mode = choice.get("mode")
    if mode not in ("auto", "required"):
        raise ResponsesError("allowed_tools mode must be auto or required", "tool_choice.mode")
    entries = choice.get("tools")
    if not isinstance(entries, list) or not entries:
        raise ResponsesError("allowed_tools needs a non-empty list of tools", "tool_choice.tools")
    selected = set()
    for i, entry in enumerate(entries):
        param = f"tool_choice.tools[{i}]"
        if not isinstance(entry, dict):
            raise ResponsesError("expected a tool object", param)
        kind, name, namespace = entry.get("type"), entry.get("name"), entry.get("namespace")
        if kind not in ("function", "custom") or not isinstance(name, str) or not name:
            raise ResponsesError("expected a named function or custom tool", param)
        if namespace is not None and (not isinstance(namespace, str) or not namespace):
            raise ResponsesError("namespace must be a non-empty string", param + ".namespace")
        flat = f"{namespace}.{name}" if namespace else name
        if names.get(flat) != (namespace, name, kind):
            raise ResponsesError("the allowed tool must match a tool declared in this request", param)
        selected.add(flat)
    filtered = [tool for tool in tools or [] if tool["name"] in selected]
    if len(filtered) != len(selected):
        raise ResponsesError("allowed tool names must be unambiguous", "tool_choice.tools")
    return filtered, mode


def text_format(req: dict):
    """`text.format` -> the chat path's response_format (None: plain text)."""
    text = req.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ResponsesError("text must be an object", "text")
    fmt = text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ResponsesError("text.format must be an object", "text.format")
    kind = fmt.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        spec = {k: fmt[k] for k in ("name", "schema", "strict", "description") if k in fmt}
        return {"type": "json_schema", "json_schema": spec}
    raise ResponsesError("text.format.type must be text, json_object or json_schema", "text.format.type")


def check_request(req: dict) -> None:
    """What this stateless server cannot do, refused before anything runs."""
    if req.get("previous_response_id"):
        raise ResponsesError("this server keeps no responses (stateless): send the whole conversation in input "
                             "instead of previous_response_id", "previous_response_id", "unsupported_parameter")
    if req.get("conversation"):
        raise ResponsesError("this server keeps no conversations (stateless): send the whole conversation in input",
                             "conversation", "unsupported_parameter")
    if req.get("background"):
        raise ResponsesError("background responses are not supported: use stream or wait for the answer",
                             "background", "unsupported_parameter")
    if req.get("prompt"):
        raise ResponsesError("stored prompt templates are not supported: send instructions and input",
                             "prompt", "unsupported_parameter")
    n = req.get("max_output_tokens")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        raise ResponsesError("max_output_tokens must be a positive whole number", "max_output_tokens")
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ResponsesError("reasoning must be an object", "reasoning")


def requested_logprobs(req: dict) -> int | None:
    """The alternatives a response's output text carries (`top_logprobs`, 0..20) when `include` names
    message.output_text.logprobs, else None; a bad top_logprobs is refused."""
    top = req.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= MAX_TOP_LOGPROBS):
        raise ResponsesError(f"top_logprobs must be a whole number from 0 to {MAX_TOP_LOGPROBS}", "top_logprobs")
    include = req.get("include") if isinstance(req.get("include"), list) else []
    return (top or 0) if "message.output_text.logprobs" in include else None


def template_kwargs(req: dict) -> dict:
    effort = (req.get("reasoning") or {}).get("effort")
    try:
        kwargs = effort_kwargs(effort)
    except ValueError as e:
        raise ResponsesError(str(e), "reasoning.effort") from None
    if isinstance(req.get("input"), list) and any(isinstance(item, dict) and item.get("type") in
            ("additional_tools", "tool_search_output") for item in req["input"]):
        # Keep initial tools in the native schema/DSML header. Only later discovery stays
        # in the conversation, so loading a plugin does not invalidate the cached prefix.
        header = list(req.get("tools") or [])
        for i in _leading_tool_items(req["input"]):
            found = req["input"][i].get("tools")
            if isinstance(found, list):
                header.extend(found)
        kwargs["_prompt_tools"] = request_tools({"tools": header, "tool_choice": req.get("tool_choice")})[0]
    return kwargs


@dataclass(frozen=True)
class _ToolRevision:
    header: list | None
    tools: list | None
    updates: tuple
    size: int


class ToolHistory:
    """Keep a named Responses conversation's tool declarations where the client first supplied them."""

    def __init__(self):
        self._revisions = OrderedDict()
        self._lock = threading.Lock()

    def replay(self, session, req: dict, tools):
        """Return the original header and changes anchored to prefixes of the client's message list."""
        items = _input_items(req.get("input"))
        if not isinstance(session, str) or not 0 < len(session) <= 4096 or not isinstance(items, list) or not items:
            return tools, ()
        # Codex can repeat its entire tool table before the first user item. It is part of the header, not the history.
        items = _without_leading_tools(items, set(_leading_tool_items(items)))
        if not items:
            return tools, ()

        def encoded(value):
            return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()

        digest = hashlib.sha256(encoded(req.get("instructions")))
        with self._lock:
            candidates = {k: v for k, v in self._revisions.items() if k[0] == session and k[1] <= len(items)}
        revision, anchor, read = None, None, 0
        for end in sorted({k[1] for k in candidates}):
            for item in items[read:end]:
                digest.update(b"\0")
                digest.update(encoded(item))
            read = end
            key = (session, end, digest.digest())
            if key in candidates:
                revision, anchor = candidates[key], key

        before = {tool["name"]: tool for tool in (revision.tools or [])} if revision else {}
        current = {tool["name"]: tool for tool in tools or []}
        if revision and before == current:
            with self._lock:
                if anchor in self._revisions:
                    self._revisions.move_to_end(anchor)
            return revision.header, revision.updates

        header, updates = tools, ()
        if revision:
            header = revision.header
            changed = [tool for name, tool in current.items() if before.get(name) != tool]
            retired = [name for name in before if name not in current]
            update = {"type": "additional_tools", "tools": changed, "_retired_tools": retired, "_catalog_update": True}
            updates = revision.updates + ((len(items), update),)

        size = len(encoded((header, tools, updates)))
        if size > (1 << 20):
            return tools, ()
        for item in items[read:]:
            digest.update(b"\0")
            digest.update(encoded(item))
        key = (session, len(items), digest.digest())
        with self._lock:
            self._revisions[key] = _ToolRevision(header, tools, updates, size)
            self._revisions.move_to_end(key)
            total = sum(entry.size for entry in self._revisions.values())
            while len(self._revisions) > 64 or total > (8 << 20):
                _, oldest = self._revisions.popitem(last=False)
                total -= oldest.size
        return header, updates


# ------------------------------------------------------------------------------------------------ output
class Assembler:
    """Builds one response's output items and typed events from Service.run's events."""

    def __init__(self, req: dict, model: str, prompt_tokens: int, names: dict, encrypted: bool,
                 validator=None, *, rid: str | None = None):
        self.validator, self.json_text = validator, []
        self.names, self.encrypted = names, encrypted
        self.prompt_tokens = prompt_tokens
        self.seq = 0
        self.item = None                             # the open output item
        self.lps: list[dict] = []                    # the answer tokens' logprobs not yet in a delta
        # Basalt's: a reasoning item's and each call item's tokens, on the item as `logprobs`
        self.want_lp = req.get(LOGPROBS_KEY) is not None
        self.lps_reasoning: list[dict] = []
        self.lps_tools: dict[int, list[dict]] = {}
        self.calls: list[dict] = []                  # the call items, in order: tool call i is calls[i]
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        self.response = {
            "id": rid or new_id("resp"), "object": "response", "created_at": int(time.time()), "status": "in_progress",
            "background": False, "error": None, "incomplete_details": None,
            "instructions": req.get("instructions"), "max_output_tokens": req.get("max_output_tokens"),
            "model": model, "output": [], "parallel_tool_calls": req.get("parallel_tool_calls", True),
            "previous_response_id": None,
            "reasoning": {"effort": reasoning.get("effort"), "summary": reasoning.get("summary")},
            "store": False, "temperature": req.get("temperature"),
            "text": req.get("text") if isinstance(req.get("text"), dict) else {"format": {"type": "text"}},
            "tool_choice": req.get("tool_choice", "auto"), "tools": req.get("tools") or [],
            "top_p": req.get("top_p"), "top_logprobs": req.get("top_logprobs"), "truncation": "disabled", "usage": None, "user": None,
            "metadata": req.get("metadata") or {}}

    # --- events
    def event(self, kind, **data) -> dict:
        e = {"type": kind, "sequence_number": self.seq, **data}
        self.seq += 1
        return e

    def snapshot(self) -> dict:
        return copy.deepcopy(self.response)

    def start(self) -> list[dict]:
        return [self.event("response.created", response=self.snapshot()),
                self.event("response.in_progress", response=self.snapshot())]

    def in_progress(self) -> dict:
        """A keep-alive event; SSE comments would not reset a client's idle timer."""
        return self.event("response.in_progress", response=self.snapshot())

    def _open(self, item) -> list[dict]:
        self.response["output"].append(item)
        self.item = item
        if self.want_lp and item["type"] in ("reasoning", "function_call", "custom_tool_call", "tool_search_call"):
            item["logprobs"] = []
            if item["type"] != "reasoning":
                self.calls.append(item)
        out = [self.event("response.output_item.added", output_index=self.index, item=copy.deepcopy(item))]
        if item["type"] == "message":
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
            item["content"].append(part)
            out.append(self.event("response.content_part.added", item_id=item["id"], output_index=self.index,
                                  content_index=0, part=copy.deepcopy(part)))
        return out

    @property
    def index(self) -> int:
        return len(self.response["output"]) - 1

    def close(self, status="completed") -> list[dict]:
        item, self.item = self.item, None
        if item is None:
            return []
        if item["type"] == "tool_search_call":
            text = item.pop("_arguments_text", "")
            if text:
                item["arguments"] = _arguments(text, "tool_search_call.arguments")
        at, out = self.response["output"].index(item), []
        item["status"] = status
        if self.want_lp and item in self.calls:
            item["logprobs"] += self.lps_tools.pop(self.calls.index(item), [])
        if item["type"] == "message":
            part = item["content"][0]
            if self.lps:
                part["logprobs"] += self.lps
                out.append(self.event("response.output_text.delta", item_id=item["id"], output_index=at,
                                      content_index=0, delta="", logprobs=self.lps))
                self.lps = []
            out += [self.event("response.output_text.done", item_id=item["id"], output_index=at, content_index=0,
                               text=part["text"], logprobs=copy.deepcopy(part["logprobs"])),
                    self.event("response.content_part.done", item_id=item["id"], output_index=at, content_index=0,
                               part=copy.deepcopy(part))]
        elif item["type"] == "reasoning":
            if self.want_lp and self.lps_reasoning:
                item["logprobs"] += self.lps_reasoning
                out.append(self.event("response.reasoning_text.delta", item_id=item["id"], output_index=at,
                                      content_index=0, delta="", logprobs=self.lps_reasoning))
                self.lps_reasoning = []
            text = item["content"][0]["text"]
            out.append(self.event("response.reasoning_text.done", item_id=item["id"], output_index=at,
                                  content_index=0, text=text))
            if self.encrypted:
                item["encrypted_content"] = ENCRYPTED_PREFIX + base64.b64encode(
                    json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")).decode("ascii")
        elif item["type"] == "function_call":
            out.append(self.event("response.function_call_arguments.done", item_id=item["id"], output_index=at,
                                  name=item["name"], arguments=item["arguments"]))
        elif item["type"] == "custom_tool_call":
            out.append(self.event("response.custom_tool_call_input.done", item_id=item["id"], output_index=at,
                                  input=item["input"]))
        out.append(self.event("response.output_item.done", output_index=at, item=copy.deepcopy(item)))
        return out

    def logprob(self, channel: str, entry: dict, index: int | None = None) -> None:
        """A generated token's logprobs (Service.run's "logprobs" event): the answer's and the thinking's ride their next
        text delta, a call's go on its item when it closes."""
        if channel == "content":
            self.lps.append(entry)
        elif channel == "reasoning":
            self.lps_reasoning.append(entry)
        else:
            self.lps_tools.setdefault(index, []).append(entry)

    def feed(self, ev: Event) -> list[dict]:
        out = []
        kind = ev.kind
        if kind == "reasoning":
            if not ev.text:
                return out
            if self.item is None or self.item["type"] != "reasoning":
                out += self.close()
                out += self._open({"id": new_id("rs"), "type": "reasoning", "status": "in_progress", "summary": [],
                                   "content": [{"type": "reasoning_text", "text": ""}]})
            self.item["content"][0]["text"] += ev.text
            extra = {}
            if self.want_lp:
                self.item["logprobs"] += self.lps_reasoning
                extra, self.lps_reasoning = {"logprobs": self.lps_reasoning}, []
            out.append(self.event("response.reasoning_text.delta", item_id=self.item["id"], output_index=self.index,
                                  content_index=0, delta=ev.text, **extra))
        elif kind == "content":
            if not ev.text:
                return out
            if self.validator is not None:
                self.json_text.append(ev.text)
                return out
            if self.item is None or self.item["type"] != "message":
                out += self.close()
                out += self._open({"id": new_id("msg"), "type": "message", "status": "in_progress",
                                   "role": "assistant", "content": []})
            self.item["content"][0]["text"] += ev.text
            self.item["content"][0]["logprobs"] += self.lps
            out.append(self.event("response.output_text.delta", item_id=self.item["id"], output_index=self.index,
                                  content_index=0, delta=ev.text, logprobs=self.lps))
            self.lps = []
        elif kind == "tool_start":
            out += self.close()
            out += self._open(self._call_item(ev))
        elif kind == "tool_args":
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:
                return out
            if item["type"] == "function_call":         # a custom tool's input is sent whole, at its end
                item["arguments"] += ev.text
                extra = {}
                if self.want_lp and item in self.calls:   # the call's tokens so far ride its delta
                    got = self.lps_tools.pop(self.calls.index(item), [])
                    item["logprobs"] += got
                    extra = {"logprobs": got}
                out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                      output_index=self.index, delta=ev.text, **extra))
            elif item["type"] == "tool_search_call":
                item["_arguments_text"] = item.get("_arguments_text", "") + ev.text
        elif kind == "tool_call":
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:     # a call that was not announced while written
                out += self.close()
                out += self._open(self._call_item(ev))
                item = self.item
                if item["type"] == "function_call":
                    item["arguments"] = json.dumps(ev.call.arguments, ensure_ascii=False)
                    out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                          output_index=self.index, delta=item["arguments"]))
            if item["type"] == "custom_tool_call":
                value = ev.call.arguments.get("input") if isinstance(ev.call.arguments, dict) else None
                item["input"] = value if isinstance(value, str) else json.dumps(ev.call.arguments, ensure_ascii=False)
                out.append(self.event("response.custom_tool_call_input.delta", item_id=item["id"],
                                      output_index=self.index, delta=item["input"]))
            elif item["type"] == "tool_search_call" and not item.get("_arguments_text") and isinstance(ev.call.arguments, dict):
                item["arguments"] = ev.call.arguments
            out += self.close()
        return out

    def _call_item(self, ev: Event) -> dict:
        namespace, name, kind = self.names.get(ev.call.name, (None, ev.call.name, "function"))
        if kind == "custom":
            item = {"id": new_id("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "input": ""}
        elif kind == "tool_search":
            item = {"id": new_id("tsc"), "type": "tool_search_call", "status": "in_progress", "call_id": ev.call.id,
                    "execution": "client", "arguments": {}}
        else:
            item = {"id": new_id("fc"), "type": "function_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "arguments": ""}
        if namespace:
            item["namespace"] = namespace
        if item["type"] == "function_call" and namespace == "collaboration" and name in (
            "spawn_agent", "send_message", "followup_task",
        ):
            # Codex uses an empty list to deliver model-generated message arguments as plaintext.
            item["encrypted_function_args"] = []
        return item

    def finish(self, done: dict) -> list[dict]:
        """Close open items, then complete the response or mark a cut-off reply incomplete."""
        length = done.get("finish") == "length"
        # an open call was cut off: incomplete whatever the finish
        unfinished = self.item is not None and self.item["type"] in (
            "function_call", "custom_tool_call", "tool_search_call")
        out = self.close("incomplete" if length or unfinished else "completed")
        if self.lps:                                         # held-back answer tokens after the message item closed
            msg = next((o for o in reversed(self.response["output"]) if o["type"] == "message"), None)
            if msg is not None:
                msg["content"][0]["logprobs"] += self.lps
            self.lps = []
        if self.lps_reasoning:                               # held-back reasoning tokens after the reasoning item closed
            if self.want_lp:
                rs = next((o for o in reversed(self.response["output"]) if o["type"] == "reasoning"), None)
                if rs is not None:
                    rs["logprobs"] += self.lps_reasoning
            self.lps_reasoning = []
        for k, entries in sorted(self.lps_tools.items()):    # a call's closing markup, after its item closed
            if k < len(self.calls):
                self.calls[k]["logprobs"] += entries
        self.lps_tools.clear()
        has_calls = any(item["type"] in ("function_call", "custom_tool_call", "tool_search_call")
                        for item in self.response["output"])
        if self.validator is not None and not has_calls:
            text = validated_json("".join(self.json_text), self.validator, done.get("finish"))
            out += self._open({"id": new_id("msg"), "type": "message", "status": "in_progress", "role": "assistant",
                               "content": []})
            self.item["content"][0]["text"] = text
            self.item["content"][0]["logprobs"] = self.lps
            out.append(self.event("response.output_text.delta", item_id=self.item["id"], output_index=self.index,
                                  content_index=0, delta=text, logprobs=self.lps))
            self.lps = []
            out += self.close()
        n = done.get("completion_tokens", 0)
        prompt = done.get("prompt_tokens", self.prompt_tokens)
        self.response["usage"] = {
            "input_tokens": prompt, "input_tokens_details": {"cached_tokens": min(done.get("reused") or 0, prompt)},
            "output_tokens": n, "output_tokens_details": {"reasoning_tokens": done.get("reasoning_tokens", 0)},
            "total_tokens": prompt + n}
        if length or unfinished:
            self.response["status"] = "incomplete"
            if length:
                self.response["incomplete_details"] = {"reason": "max_output_tokens"}
            return out + [self.event("response.incomplete", response=self.snapshot())]
        self.response["status"] = "completed"
        self.response["completed_at"] = int(time.time())
        return out + [self.event("response.completed", response=self.snapshot())]

    def failed(self, message: str, code: str = "server_error") -> dict:
        """response.failed: an error after the stream started (the HTTP status is already sent)."""
        if self.item is not None:
            self.item["status"] = "incomplete"
            self.item = None
        self.response["status"] = "failed"
        self.response["error"] = {"code": code, "message": message}
        return self.event("response.failed", response=self.snapshot())


def collect(events) -> dict | None:
    """The non-streaming answer: the latest response object in `events` (None if none was emitted)."""
    last = None
    for e in events:
        if isinstance(e, dict) and "response" in e:
            last = e["response"]
    return last
