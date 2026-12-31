# syntax=docker/dockerfile:1

# ---- Stage 1: Build static-free pure-Rust release binary ----
FROM rust:1-bookworm AS builder

WORKDIR /build

# Cache dependencies first
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && echo "fn main() {}" > src/main.rs \
    && cargo build --release \
    && rm -rf src

# Build real karv binary
COPY src ./src
RUN touch src/main.rs && cargo build --release --locked \
    && /build/target/release/karv --version

# ---- Stage 2: Minimal runtime image (~35-45 MB, zero GPU/Python/ffmpeg deps) ----
FROM debian:bookworm-slim AS runtime

RUN useradd --create-home --uid 10001 karv \
    && mkdir -p /workspace \
    && chown -R karv:karv /workspace

COPY --from=builder /build/target/release/karv /usr/local/bin/karv

USER karv
WORKDIR /workspace

ENV KARV_PROJECTS_DIR=/workspace \
    KARV_HOST=0.0.0.0

EXPOSE 4729

ENTRYPOINT ["karv"]
CMD ["--help"]
