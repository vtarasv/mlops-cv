SUMMARY = "MediaMTX media server: serves the edge overlay stream over WebRTC (WHEP)"
HOMEPAGE = "https://github.com/bluenviron/mediamtx"
LICENSE = "MIT"
LIC_FILES_CHKSUM = "file://LICENSE;md5=77fd2623bd5398430be5ce60489c2e81"

# The release binary: the layers' Go is older than MediaMTX needs.
SRC_URI = " \
    https://github.com/bluenviron/mediamtx/releases/download/v${PV}/mediamtx_v${PV}_linux_arm64.tar.gz;subdir=${BP} \
    file://mediamtx.yml \
    file://mediamtx.service \
"
SRC_URI[sha256sum] = "8e87db9faa4f875a1edbae708cfc817ded30ea24a0a249a7f30ae46015d53bf7"

COMPATIBLE_HOST = "aarch64.*-linux"

inherit systemd

do_configure[noexec] = "1"
do_compile[noexec] = "1"

do_install() {
    install -D -m 0755 ${S}/mediamtx ${D}${bindir}/mediamtx
    install -D -m 0644 ${UNPACKDIR}/mediamtx.yml ${D}${sysconfdir}/mediamtx.yml
    install -D -m 0644 ${UNPACKDIR}/mediamtx.service ${D}${systemd_system_unitdir}/mediamtx.service
}

SYSTEMD_SERVICE:${PN} = "mediamtx.service"
