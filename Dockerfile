# Image de démonstration : compile CardSense, exécute les tests et pré-entraîne le classifieur.
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config \
        libopencv-dev libtesseract-dev libleptonica-dev tesseract-ocr-eng tesseract-ocr-fra \
        libgtest-dev nlohmann-json3-dev libcpp-httplib-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY apps apps
COPY tests tests
COPY assets assets
COPY web web

RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build \
    && OMP_THREAD_LIMIT=1 ctest --test-dir build --output-on-failure \
    && cp build/cardsense build/cardsense_synth build/cardsense_bench build/cardsense_serveur /usr/local/bin/ \
    && mkdir -p /opt/cardsense && cp -r assets web /opt/cardsense/

ENV CARDSENSE_FONTS=/opt/cardsense/assets \
    XDG_CACHE_HOME=/opt/cardsense/cache \
    OMP_THREAD_LIMIT=1
# Le classifieur de glyphes est entraîné une fois pour toutes pendant la construction de l'image.
RUN cardsense entrainer

WORKDIR /data
EXPOSE 8080
# Service REST et page de démo : docker run -p 8080:8080 --entrypoint cardsense_serveur cardsense
ENTRYPOINT ["cardsense"]
CMD ["--help"]
