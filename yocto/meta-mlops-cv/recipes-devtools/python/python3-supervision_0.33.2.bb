SUMMARY = "Computer-vision utilities (trackers' detection type)"
HOMEPAGE = "https://github.com/roboflow/supervision"
LICENSE = "MIT"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/MIT;md5=0835ade698e0bcf8506ecda2f7b4f302"

WHEEL = "supervision-${PV}-py3-none-any.whl"
SRC_URI = "https://files.pythonhosted.org/packages/69/b6/d21f60e929a010f230dfbe457a820b2828584fbcd304653caf089841caaf/${WHEEL}"
SRC_URI[sha256sum] = "d2dad581bdd488e41d983dc28963b6a5047cb1e3eeac3a476bf65293aff8decb"

require python3-wheel.inc

# Without av and matplotlib: only video I/O and plotting import them, never the tracker path.
RDEPENDS:${PN} = "python3-core python3-numpy python3-scipy python3-opencv python3-pillow \
    python3-pyyaml python3-requests python3-tqdm python3-defusedxml python3-pydeprecate"
