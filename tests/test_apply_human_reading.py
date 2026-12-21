"""人が目で読んだ文字を入れる共通の関数 (CLI の apply_text と GUI の「3. 読む」)"""
import pandas as pd

from comptea import correct_text
from comptea.pipeline import read


def _df():
    return pd.DataFrame({
        'cell_id': [1, 2],
        'obj_name': ['comp', 'species_col'],
        'text': ['x', 'y'],
        'corrected': [None, None],
        'status': [None, None],
    })


def test_入力は読みとして補正を通す():
    d = _df()
    fixed = read.apply_human_reading(d, 0, '5・5')
    want = correct_text.correct_cell('comp', '5・5')
    assert d.loc[0, 'text'] == '5・5'          # 入力はそのまま読みに残す
    assert d.loc[0, 'corrected'] == want['corrected']
    assert d.loc[0, 'status'] == want['status']
    assert fixed == want
    assert d.loc[1, 'text'] == 'y'             # 他のセルは動かさない


def test_byとnote_tagは渡したときだけ書く():
    d = _df()
    read.apply_human_reading(d, 0, '+')
    assert 'read_by' not in d.columns and 'note' not in d.columns
    read.apply_human_reading(d, 1, 'ヤマブドウ', by='ai', note_tag='hand')
    assert d.loc[1, 'read_by'] == 'ai'
    assert d.loc[1, 'note'] == 'hand'
    read.apply_human_reading(d, 1, 'ヤマブドウ', note_tag='hand')   # 2 回目は足さない
    assert d.loc[1, 'note'] == 'hand'


def test_既存のnoteに足す_欠測はnanにしない():
    d = _df()
    d['note'] = [float('nan'), 'ndl']
    read.apply_human_reading(d, 0, '+', note_tag='hand')
    read.apply_human_reading(d, 1, 'ヤマブドウ', note_tag='hand')
    assert d.loc[0, 'note'] == 'hand'
    assert d.loc[1, 'note'] == 'ndl;hand'
