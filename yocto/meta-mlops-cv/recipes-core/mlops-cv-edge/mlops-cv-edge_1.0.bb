SUMMARY = "systemd unit running mlops_cv.edge.track_view from the /data checkout"
LICENSE = "AGPL-3.0-only"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/AGPL-3.0-only;md5=73f1eb20517c55bf9493b7dd6e480788"

SRC_URI = "file://mlops-cv-edge.service"
S = "${UNPACKDIR}"

inherit systemd allarch

do_install() {
    install -D -m 0644 ${UNPACKDIR}/mlops-cv-edge.service ${D}${systemd_system_unitdir}/mlops-cv-edge.service
}

SYSTEMD_SERVICE:${PN} = "mlops-cv-edge.service"
RDEPENDS:${PN} = "python3-core mediamtx"
