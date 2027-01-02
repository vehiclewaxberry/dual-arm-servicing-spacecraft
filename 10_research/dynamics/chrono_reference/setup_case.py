"""从主仓库冻结源在临时目录提取参数，避免改写原求解器的 data/ 或 results/。"""
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager

SOURCE = Path(__file__).resolve().parents[1]/'coupled_solver'
INPUT = SOURCE.parents[2]/'01_project'/'model_inputs'
TABLE = 's29r_wing_parameters.csv'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def baseline():
    # 旧求解器使用同目录顶层模块名。复制到私有目录，进程退出后不留临时表。
    with TemporaryDirectory(prefix='s29ref-') as root:
        scratch = Path(root)/'10_research'/'dynamics'/'coupled_solver'
        scratch.mkdir(parents=True)
        tmp = str(scratch)
        names = [p.stem for p in SOURCE.glob('*.py')] + ['assembly', 'wings']
        if any(name in sys.modules for name in names):
            raise RuntimeError('请在独立 Python 进程中运行本算例，避免加载旧参数')
        for p in [*SOURCE.glob('*.py'), SOURCE/TABLE]:
            shutil.copyfile(p, Path(tmp)/p.name)
        sys.path.insert(0,tmp)
        try:
            import extract
            extract.main(INPUT/'parameters')
            yield {p.name: sha(p) for p in [*SOURCE.glob('*.py'), SOURCE/TABLE, INPUT/'research_inputs.json']}
        finally:
            sys.path.remove(tmp)
            for name in names:
                sys.modules.pop(name, None)
