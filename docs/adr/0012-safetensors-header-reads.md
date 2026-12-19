# ADR-0012: the catalog reads safetensors headers for the fit estimate

- Status: accepted
- Date: 2026-12-19

## Context

The recipe builder estimates per-node memory from the checkpoint size. That
is right for tensor parallelism, which splits every weight evenly, but not
for expert parallelism ([ADR-0005](0005-generated-recipes.md) placements),
where every rank holds all non-expert weights and only the routed experts
split, nor for Engram tables kept on disk. DeepSeek V4.1 Flash shows the
gap: 510 GB in total, 296 GB of routed experts and 203 GB of Engram tables.
Only the safetensors header of each shard lists tensor sizes, and the Hub
serves shards from its CDN (`us.aws.cdn.hf.co`, `cdn-lfs*.hf.co`,
`cas-bridge.xethub.hf.co`), which the catalog deliberately never contacted:
it read JSON from `huggingface.co` only.

## Decision

1. **Read headers, never weights.** For a model whose `config.json` names
   routed experts or Engram layers, an inspection reads each shard's 8-byte
   header length and then its header with `Range` requests, at most 16 MiB
   per header, 256 shards and eight requests at a time. A `206` must answer
   exactly the requested range; a `200` is read only up to the requested
   length.
2. **A narrow second host rule.** The request starts at the shard's
   `resolve` URL at the pinned commit on `huggingface.co`. Only for this
   request, redirects and the final URL may also be an HTTPS subdomain of
   `hf.co` without userinfo or port. JSON documents keep the existing
   allowlist, so a config file in LFS still fails closed. `Authorization`
   is dropped at the first cross-host hop, so the token never reaches the
   CDN.
3. **Untrusted headers fail closed to unknown.** Each tensor's offsets must
   be integers inside the shard's data, and their sum must fit in it. Routed
   experts are tensors matching `.experts.` (not `shared_experts`) and Engram
   tables `.engram.embed.`. If a header cannot be read or parsed, or no
   tensor matches the experts or Engram layers the config names, the
   estimates that need these sizes say they cannot be estimated; the
   inspection still succeeds, and the failure is not cached.

## Alternatives

- **Allowlist the CDN for every request.** Rejected: JSON fetches would then
  follow redirects to any blob host.
- **Estimate from `config.json` arithmetic.** Rejected: expert and table
  sizes depend on quantization and layout per model; a wrong formula would
  give a plausible but wrong number.
- **Read `model.safetensors.index.json`.** Rejected: it maps tensors to
  shards but carries no per-tensor sizes.

## Consequences

- An inspection of such a model makes two `GET`s per shard through the CDN;
  DeepSeek V4.1 Flash (48 shards) took 7 to 16 seconds on 2026-12-19.
- A naming scheme that neither pattern matches, such as a fused GraniteMoE
  layout, leaves the expert-parallel estimate unknown until the pattern is
  extended.
- The estimate counts every listed tensor, including multi-token-prediction
  layers that vLLM loads only for speculative decoding, so it errs high.
