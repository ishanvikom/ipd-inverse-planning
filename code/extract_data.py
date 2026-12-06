"""Step 0: convert the human data from the Nay & Vorobeychik (2016) meta-dataset into a
pandas pickle (nv2.pkl) that data.py reads.

Get the data first:
    git clone --depth 1 https://github.com/JohnNay/datafsm.git
(the file is datafsm/data/NV_games.rda; R is not needed, pyreadr reads it directly).
"""
import sys
import pyreadr

path = sys.argv[1] if len(sys.argv) > 1 else 'datafsm/data/NV_games.rda'
df = pyreadr.read_r(path)['NV_games'].reset_index(drop=True)
df['md'] = (df['my.decision'] == 'coop').astype(int)      # 1 = cooperated
df['gid'] = (df.period == 1).cumsum()                     # one id per player-game
df.to_pickle('nv2.pkl')
print(df.shape, 'rows saved to nv2.pkl')
