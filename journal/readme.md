


## Notes on what I did

### General notes

- The folder `/Users/m.wehrens/Data_UVA/2026_02_araplants_highthroughput/TRAINING/ORIGINALS-all-202604/SP_CR_Collaborator_ArabidopsisMutants_RawFiles` holds example files to test the script.

### 25-11-2026

- [X] Write the proof of principle script into a pipeline
    - [X] First, fix the last part, the plotting section, of `pipelineclean_phase4_postprocessing.py`, as it is misbehaving with label colors
    - [X] Continue making pipeline using Claude
    - [X] Check Claude-generated code
    - [ ] Check some left-over Claude-generated code
        - [ ] Plots weren't extensively checked
        - [ ] Calibration code wasn't extensively checked 
            - (needs to be updated later anyways)
        - [ ] CLI interface hasn't been human-checked
    - [ ] Create `if main:` parts that allow calling
    directly from CLI

        
        
- [ ] Current PNGs are 8-bit, clipped, possibly gamma-encoded, and have no exposure metadata. Perhaps there exists 16 bit raw data? Are there issues with using those? Also it would be good to have access to metadata.
- [ ] Check whether training of the U-net 

### 30-04-2026

- Obtained annotation files for 11 RGB images of plants.
    - Only leafs where annotated
    - Where delivered in tif format. I converted them from tif to npy using
    `dev/helpers/convert_tifs_to_npy.py` (custom script). Then copied and renamed
    them (`_tile_seg` instead `_plantmask` suffix) as required to be used as 
    segmentation input. 
    - See folder `Training_set_Ara_Xantho_202604/` for original annotations,
    matching images I collected in `ORIGINALS_sel_202604/`. Conversion can be 
    found in `TRAINING-singlelayer/`
- Created separate soil annotation for these files myself;
    - By creating a new annotation script `dev/advanced/phase1_annotate-soil.py`
    - See folder `Training_set_Ara_Xantho_202604_soil_MW/`
- Merged the two annotations using
    - `dev/advanced/merging-two-annotations.py`
    - See folder `./TRAINING_DATA/TRAINING_2layers/`    
- Finalized training folder by
    - going over all images with `pipelineclean_phase1_example_arabtop.py`
    - See folder `./TRAINING_DATA/TRAINING_2layers/`