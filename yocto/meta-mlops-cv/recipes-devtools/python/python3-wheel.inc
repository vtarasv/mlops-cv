# Installs a prebuilt wheel (WHEEL, fetched in SRC_URI) by unzipping it into site-packages.
S = "${UNPACKDIR}"

inherit python3-dir

DEPENDS += "unzip-native"

do_configure[noexec] = "1"
do_compile[noexec] = "1"

do_install() {
    install -d ${D}${PYTHON_SITEPACKAGES_DIR}
    unzip -q ${UNPACKDIR}/${WHEEL} -d ${D}${PYTHON_SITEPACKAGES_DIR}
}

FILES:${PN} = "${PYTHON_SITEPACKAGES_DIR}"
