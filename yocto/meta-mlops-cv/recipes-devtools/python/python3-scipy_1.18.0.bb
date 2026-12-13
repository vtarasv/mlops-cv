SUMMARY = "SciPy, upstream's prebuilt cp314 aarch64 wheel"
HOMEPAGE = "https://scipy.org"
# The wheel vendors OpenBLAS (BSD-3-Clause) and libgfortran (GCC runtime).
LICENSE = "BSD-3-Clause & GPL-3.0-with-GCC-exception"
LIC_FILES_CHKSUM = " \
    file://${COMMON_LICENSE_DIR}/BSD-3-Clause;md5=550794465ba0ec5312d6919e203a55f9 \
    file://${COMMON_LICENSE_DIR}/GPL-3.0-with-GCC-exception;md5=aef5f35c9272f508be848cd99e0151df \
"

WHEEL = "scipy-${PV}-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"
SRC_URI = "https://files.pythonhosted.org/packages/f6/e6/ba89ec5abf6ee9257c0d1ec985573f3ae32742c24bc03e016388a40b1b15/${WHEEL}"
SRC_URI[sha256sum] = "40395a5fcd1abee49a5c7aaa98c29db393eedc835138560a588c47ec16156690"

require python3-wheel.inc

INSANE_SKIP:${PN} += "already-stripped"
# Same auditwheel renaming as python3-ncnn: scipy.libs/ loads through RPATH.
SKIP_FILEDEPS:${PN} = "1"
RDEPENDS:${PN} = "python3-core python3-numpy"
