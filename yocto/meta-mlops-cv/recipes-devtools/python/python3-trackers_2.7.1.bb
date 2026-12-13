SUMMARY = "Multi-object trackers (ByteTrack, BoT-SORT)"
HOMEPAGE = "https://github.com/roboflow/trackers"
LICENSE = "Apache-2.0"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/Apache-2.0;md5=89aea4e17d99a7cacdbeed46a0096b10"

WHEEL = "trackers-${PV}-py3-none-any.whl"
SRC_URI = "https://files.pythonhosted.org/packages/ca/49/691d12bce74ccd50b1b53870c9b4f685a6478022f5ff4b15f7f0771a1de4/${WHEEL}"
SRC_URI[sha256sum] = "321f19a2040d094da752b0a98ff3b16c75ce5eaf38ec41d05d25962d7b5b34c7"

require python3-wheel.inc

# Without jsonargparse and docstring-parser: only the `trackers` CLI imports them.
RDEPENDS:${PN} = "python3-core python3-numpy python3-scipy python3-opencv python3-supervision \
    python3-rich python3-requests python3-pydeprecate"
