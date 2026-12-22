ARG PYTHON_IMAGE
FROM ${PYTHON_IMAGE}
WORKDIR /work
COPY pyproject.toml uv.lock .python-version ./
COPY scripts/voice_env.sh scripts/voice_env.sh
COPY src/ src/
RUN bash scripts/voice_env.sh
ENTRYPOINT ["/opt/osd/bin/python"]
