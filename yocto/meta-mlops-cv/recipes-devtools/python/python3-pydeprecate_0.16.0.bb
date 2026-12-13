SUMMARY = "Deprecation decorators (supervision's and trackers' dependency)"
HOMEPAGE = "https://github.com/Borda/pyDeprecate"
LICENSE = "Apache-2.0"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/Apache-2.0;md5=89aea4e17d99a7cacdbeed46a0096b10"

WHEEL = "pydeprecate-${PV}-py3-none-any.whl"
SRC_URI = "https://files.pythonhosted.org/packages/b2/7f/c11515a1f150227a5b79f8ae73187193258ae9066252dfc1901393668875/${WHEEL}"
SRC_URI[sha256sum] = "22481535fd81309250f7b73fd06b1d2f36f439b87f853f6b28ee7a643c639a5a"

require python3-wheel.inc

RDEPENDS:${PN} = "python3-core"
