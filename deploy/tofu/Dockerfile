# OpenTofu for offline module work (validate, test with mocked providers), run through
# scripts/tofu. Built as the OpenTofu docs recommend from 1.10 on: copy the binary out of the
# minimal image instead of running the official image directly.
FROM ghcr.io/opentofu/opentofu:1.13-minimal@sha256:e7cb7de7e0da44750e7023987ce7a9792c32965a538d21427dce33015fdb607e AS tofu

FROM alpine:3.22@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f
RUN apk add --no-cache ca-certificates git
COPY --from=tofu /usr/local/bin/tofu /usr/local/bin/tofu
WORKDIR /workspace
ENTRYPOINT ["tofu"]
