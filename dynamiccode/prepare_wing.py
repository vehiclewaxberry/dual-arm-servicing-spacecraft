"""Read two fixed-format engineering records from an existing local Git history.
This script neither fetches remote content nor checks out another revision.
"""
import csv
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = '622f40c8211932858af09aeeb92f597a89a03b35'
PREFIX = '20_engineering/F3R2_M7_MECHANICAL_FINAL_DESIGN_CLOSURE_V1/'
GEOMETRY = 'ecr_solar_array_r2/SOLAR_ARRAY_R2_GEOMETRY_CANDIDATE_V1.yaml'
MODEL = 'r2_full_flex_closure/round4_hf_rom_v3/R2_HF_MODEL_V3.yaml'


def record(name):
    result = subprocess.run(['git', 'show', REV + ':' + PREFIX + name],
                            cwd=HERE, capture_output=True)
    if result.returncode:
        raise RuntimeError('R2 reference not in local history. See README.md for optional inputs.')
    return result.stdout.decode('utf-8-sig').replace('\r\n', '\n')


def scalar(block, name):
    # Pinned records only. Reject missing/ambiguous fields and non-numeric text.
    found = re.findall(r'^[ ]*'+re.escape(name)+r':[ ]*([0-9.eE+-]+)[ ]*$',block,re.M)
    if len(found) != 1:
        raise ValueError('Expected one numeric field: ' + name)
    return float(found[0])


def rows(geo, model):
    plan = re.findall(r'^  leaf_planform_mm: \[([0-9.]+), *([0-9.]+)\]$',geo,re.M)
    if len(plan) != 1:
        raise ValueError('Missing or ambiguous leaf planform')
    chord, span = (float(x)/1000 for x in plan[0])
    thickness = scalar(geo, 'leaf_thickness_mm')/1000
    mass = scalar(model.split('\n  leaf_mass_kg:\n',1)[1].split('\n  EI_Nm2:',1)[0], 'value')
    gap = scalar(model, 'STACK_STANDOFF_mm')/1000
    corners = '\n'+model.split('\n  corners:\n',1)[1]
    for level in ('LOW','NOMINAL','HIGH'):
        block = corners.split('\n    '+level+':\n')
        if len(block) != 2:
            raise ValueError('Missing or duplicated reference case '+level)
        part = block[1]
        part = re.split(r'\n {0,4}\S',part,maxsplit=1)[0]
        ei,gj,root,k,zeta = (scalar(part,key) for key in ('EI','GJ','k_root','k_inter','zeta'))
        yield level,span,chord,thickness,mass,ei,gj,root,k,k,zeta,gap


def main():
    values = list(rows(record(GEOMETRY),record(MODEL)))
    dest = HERE / 'data' / 'wing_r2.csv'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('case','span_m','chord_m','thickness_m','leaf_mass_kg',
                         'EI_Nm2','GJ_Nm2','k_root_Nm_rad','k_12_Nm_rad','k_23_Nm_rad',
                         'zeta','gap_m'))
        writer.writerows(values)
    print('Prepared historical R2 inputs locally:',dest)


if __name__ == '__main__':
    main()
