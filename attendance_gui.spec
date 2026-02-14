# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['attendance_gui.py'],
    pathex=['.'],
    binaries=[],
    datas=[
        ('cascades/haarcascade_frontalface_default.xml', 'cascades'),
        ('trained_lbph.yml', '.'),
        ('labels.npy', '.'),
        ('attendance.csv', '.'),
    ],
    hiddenimports=['cv2'],
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    datas=[
    ('cascades/haarcascade_frontalface_default.xml', 'cascades'),
    ('trained_lbph.yml', '.'),
    ('labels.npy', '.'),
    ('attendance.csv', '.'),
],
    name='attendance_gui',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
