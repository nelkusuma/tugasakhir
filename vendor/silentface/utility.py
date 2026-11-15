# Disalin dari Silent-Face-Anti-Spoofing (Minivision), src/utility.py -- Apache License 2.0.
# Hanya fungsi get_kernel yang dipakai di proyek ini.

def get_kernel(height, width):
    kernel_size = ((height + 15) // 16, (width + 15) // 16)
    return kernel_size
