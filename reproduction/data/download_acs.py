#!/usr/bin/env python3
"""Download the 2018 ACS 1-Year PUMS person files used by ACSOccupation (CA, NY, TX) and ACSOccupation-Large
(ten states) into data/2018/1-Year/ (about 1.2 GB). The loaders also do this automatically on first use.

    python data/download_acs.py
"""
from pathlib import Path

from folktables import ACSDataSource

STATES = ["CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI"]
root = Path(__file__).resolve().parent
ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir=str(root)).get_data(states=STATES, download=True)
print("ACS files in", root / "2018" / "1-Year")
