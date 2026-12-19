# ADR-0011: recipes can run operator-pinned local images

- Status: accepted
- Date: 2026-12-19

## Context

[ADR-0005](0005-generated-recipes.md) limits generated recipes to official
vLLM releases. Some models need a change that is merged upstream but not
released yet: the six-node DeepSeek V4.1 Flash layout reads the Engram
tables from each node's NVMe instead of memory, which vLLM releases refuse
for that model. A hand-reviewed profile would work, but it pins
its own scripts and launcher and gives up the builder's settings, placement
and lifecycle. The browser must still never name a file, image or command.

## Decision

1. **The operator pins the image, the browser picks it.** A local image is an
   entry in `<config>/local-images.json`: an id, the official base image by
   arm64 digest with its release tag, a build context below the controller
   home with every file pinned by SHA-256, and the features the image adds
   (today only `engram-disk-offload`). Drafts name an entry by id; the API
   cannot add or change one.
2. **Verified whenever it is used.** Saving a draft and starting its prepare
   re-read every pinned file and refuse a file outside its context, with
   another hash, or a Dockerfile whose `FROM` names anything but the base.
   The draft pins a hash over the base, the Dockerfile name and the file
   hashes, and the image tag `dgx-spark-controller/vllm-local:<id>-<hash[:16]>`
   derives from it, so a changed entry is a new image and an old draft is
   refused until it is saved again.
3. **Built once, copied to every rank.** Prepare streams exactly the pinned
   files into `docker build` on the head, on top of the pulled base, and
   streams `docker save` into `docker load` on each worker through the
   controller's SSH sessions; a cancel closes those sessions at once. Every
   worker must then hold the head's image content (layer diff IDs,
   environment and user), which unlike the image ID is the same in the
   containerd and the `overlay2` image store, and the generated profile pins
   each node's image ID like any other.
4. **Features gate settings.** A setting that only a local image supports,
   such as `engram_disk_offload`, is refused at save unless the draft's
   runtime declares the feature. Prepare still checks the image's installed
   vLLM for the options the draft uses, as it does for a release.

## Alternatives

- **Build on every node.** Rejected: Docker builds are not reproducible, so
  the ranks would run different image IDs and readiness could not pin one.
- **Push to a registry.** Rejected: it needs a registry the nodes trust and
  credentials the controller does not hold.
- **Let the API upload a Dockerfile or name a path.** Rejected: it would
  turn the browser into a build service on the nodes.
- **A hand-reviewed profile.** Still possible, but it duplicates the
  template, placement and settings the builder already validates.

## Consequences

- The operator who writes `local-images.json` is trusted like the author of
  a reviewed profile; what the Dockerfile fetches during the build is only as
  pinned as the Dockerfile makes it.
- The workers must use one Docker image store among themselves, because the
  profile pins a single worker image ID; the head may use the other store.
- Recipe delete never removes a local image; the operator removes it by tag.
- Generated profiles from local images stay unqualified, like every
  generated profile.
