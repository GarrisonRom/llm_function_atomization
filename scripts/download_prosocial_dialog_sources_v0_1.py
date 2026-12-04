#!/usr/bin/env python3
"""Reuse the pinned, sequential source downloader for ProsocialDialog."""
from pathlib import Path
import download_helpsteer3_process_sources_v0_1 as downloader

downloader.CONFIG=Path.cwd()/'configs/data/prosocial_dialog_sources_v0_1.json'
downloader.RUN=Path.cwd()/'outputs/data_audits/functional_atoms_v0_10_2/prosocial_dialog_download_v0_1'

if __name__=='__main__':downloader.main()
