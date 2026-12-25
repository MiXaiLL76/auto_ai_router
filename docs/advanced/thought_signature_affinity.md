# Gemini Thought-Signature Affinity

Gemini 3 and 4 attach a **thought signature** to every function call (and, on
prefix-bound models such as Gemini 4 Neon/Hydrogen/Helium, to answer text). The
client must send the signature back with the next turn, and only the platform
that issued it verifies it: a signature issued by **Vertex AI** is refused by
the **Gemini API** and the other way round, with HTTP 400 `Invalid thought signature` / `Corrupted thought signature`.

The router therefore remembers which credential issued a signature and routes a
turn carrying it back to that credential.

## How it works

1. **Remember.** After a successful response from a Vertex AI or Gemini API
   credential, every thought signature handed to the client is stored as
   `sha256(signature) -> credential name` in the same store as session-sticky
   bindings (`session_sticky_enabled` / Redis when configured), with its own
   24-hour TTL. Failed or cut-off attempts record nothing. The response format
   sent to the client is unchanged: signatures keep travelling in the tool call
   `id` / `call_id` after `__thought__`, in `provider_specific_fields`
   (`thought_signature` / `thought_signatures`) and in `thought_signature` of a
   Responses `output_text` part.
2. **Route.** Before credential selection the router finds the **last**
   signature in the request body (Chat and Responses, stream and non-stream).
   If its issuer is known, the turn goes to:
   1. the credential that issued it;
   2. another credential of the same Google project — Vertex AI matches by
      `project_id`, the Gemini API by API key (the only project identifier an
      AI Studio key has);
   3. another project of the same platform: Vertex AI → Vertex AI, Gemini API →
      Gemini API.
3. **Never cross platforms.** A credential of the other platform is never tried
   for a turn carrying a known signature: it would refuse the signature with a
   400\. When the issuing platform has nothing available the client gets the
   usual no-credentials error (`429`, or `503` under a credential scope
   restriction). Retries of such a turn
   follow the same project → platform order and do not fall back to a proxy
   credential.
4. **Unknown signatures are routed as before.** An old conversation, an expired
   record (older than 24 h), or a signature the router never issued leaves
   selection untouched — as do requests without signatures.

`session_id` is ignored for such a turn: routing by the signature works even
when the client sends a new session id every request, or the issuing credential
has a worse priority than another one.

## Logs

The chosen reason is recorded on the spend event and in `air.logs`:
`credential_routing_reason` is one of `thought_signature_owner`,
`thought_signature_project`, `thought_signature_platform`, and empty for every
ordinary turn. The same choice is logged at INFO level ("Thought-signature
routing: ...").

## Configuration

None: the store is always on (Redis when the router has it, replica-local
otherwise) with a fixed 24-hour TTL.
