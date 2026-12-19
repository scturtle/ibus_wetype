"""Download and extract only the pinned Windows resources. Never run the installer."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import TEMPLATE, config_path, read_config

VERSION = '3.0.4.16'
URL = f'https://download.z.weixin.qq.com/app/win/WeTypeSetup_{VERSION}_3.exe'
INSTALLER = '870b31b382f2e933436bf1ee669a355628ae406aff581c8019e85737b9aad4d9'
TENCENT = 'a7d0aff6774068a4f37485b7e61cbf9d31b65190aaedfe8cb79ebd3c65cbce76'
JIANPIN = 'bwcjpmac_jianpin.bin'
# SHA-256 from the verified 3.0.4.16 BuildIn directory.
FILES = {
    'index.json': '077648b4b031b03af6eb45b5caa6e2ef6187d55e462bee78b0c0deae9b746063',
    'hpmac_base.bin': '23625b7998013f22d2d264a854384b776e0f8a2435c738999cec9d76a0816295',
    'bwcnmac.bin': '0bcd607f9c1b6577b214f2ed1131b0644d0b8be75e5ba94ae60099051a28687b',
    'bwcnenmac.bin': '1fb9978e6ef858ec7b62e64902e77960bb5f3bad9c7bce896be9a60cdf03a9ed',
    JIANPIN: '6b25f7cf22fd1744f5b9982b3d50a160071c682f3a0a04cfbaf0816a2b3595c5',
    'slwd_pc_second_level.bin': '2d572683d510236cbbfd64b57a24da3a974e854cd9e79d6de65fb1f1a193dbb8',
    'prism_v2.bin': 'ffce16409c1237a73e19a5c61e4c845f46c5bbb0ddba6e0b7957409031feebce',
    'bwcnmacv8.bin': '0825428d0a6e29cdae46284c2dd4fbe87c3e65e13c0ead7455b85348c1782d47',
    'ckvdmac.bin': '96dc854048331d760e326ab08a1ddc2befb6050fd8d49879ce18a29c94be7f16',
    'pcc.bin': '39f2e6eb1ce5c75b9016f225a92cf35fae9186dd26dc7593f206dcb2a5f76769',
    'lmcnmac.bin': '79a5a0d743aa573f928c4bbc19f9117cc88fe0b0580d995026e9b09c2af6c6b2',
    'wsd.bin': '9718ae8f2483e6f259da96fbfd3cec6281b4b3ceb90e25f0e29510b2c563698d',
    'mdltrpc.bin': '4795dfe3c552c41c4ed85e5339f04a4ccd28ffc9007c713ed540c3c977a933ac',
    'nlrgpt2_nnlm.bin': 'c2e3f06c3f67f1b1765e1d55046e20842d66fd463f1aa0933097930c5238dc47',
}


def verify(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 校验失败：{path}')


def verify_bundle(root, names=FILES):
    for name in names:
        verify(root / name, FILES[name])


def install(target, installer=None):
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f'不能写入：{target}')
    upgrade = target.is_dir() and any(target.iterdir())
    if upgrade:
        # Only the original, fully verified 13-file installation can be extended.
        try:
            verify_bundle(target, FILES.keys() - {JIANPIN})
            extra = target / JIANPIN
            if extra.exists() or extra.is_symlink():
                verify(extra, FILES[JIANPIN])
                return
        except (OSError, ValueError) as exc:
            raise ValueError(f'已有目录不完整或版本不符，未覆盖 {target}：{exc}') from exc

    seven = shutil.which('7z') or shutil.which('7zz')
    if not seven or not shutil.which('osslsigncode') or (not installer and not shutil.which('curl')):
        raise ValueError('请先安装 7zip、osslsigncode 和 curl。')

    target.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the destination filesystem: failures never publish a partial bundle.
    with TemporaryDirectory(dir=target.parent) as tmp:
        exe = Path(tmp) / 'setup.exe'
        if installer:
            shutil.copyfile(installer, exe)
        else:
            print(f'下载资源安装包 {VERSION}：{URL}', flush=True)
            subprocess.run(['curl', '-q', '-fSL', '--proto', '=https', '--retry', '3',
                            '--connect-timeout', '20', '--max-filesize', '223176448',
                            '-o', exe, URL], check=True)
        verify(exe, INSTALLER)
        subprocess.run(['osslsigncode', 'verify', '-require-leaf-hash', 'sha256:' + TENCENT,
                        '-in', exe], check=True, stdout=subprocess.DEVNULL)
        stage = Path(tmp) / 'BuildIn'
        names = (JIANPIN,) if upgrade else FILES
        members = [f'{VERSION}/BuildIn/{name}' for name in names]
        subprocess.run([seven, 'e', '-y', f'-o{stage}', exe, *members], check=True,
                       stdout=subprocess.DEVNULL)
        verify_bundle(stage, names)
        if upgrade:
            # Publish a single verified file atomically, never replace an existing one.
            try:
                extra.hardlink_to(stage / JIANPIN)
            except FileExistsError:
                verify(extra, FILES[JIANPIN])
        else:
            stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description='下载并校验安装包，提取词库和模型。')
    parser.add_argument('--installer', type=Path, help='使用已有的 3.0.4.16 安装包，不下载')
    args = parser.parse_args()
    try:
        target = read_config().bundle
        install(target, args.installer)
        path = config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('x', encoding='utf-8') as out:
                out.write(TEMPLATE)
        print(f'资源已就绪：{target}\n配置文件：{path}')
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'资源准备失败：{exc}\n')


if __name__ == '__main__':
    main()
