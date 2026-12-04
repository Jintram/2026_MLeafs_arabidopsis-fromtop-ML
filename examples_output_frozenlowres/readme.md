
### About output example

Code used to generate it (see main readme for more info):

```sh
# Segment
python cli_phase3_segmentation.py example_input examples_output_frozenlowres --DPI_plots 150
 
# Analyze
python cli_phase4_postprocessing.py example_input examples_output_frozenlowres --save_plant_pdfs True --resolution_overview 300 --resolution_plant 100
 ```
 
 The resolutions are intentionally very low, to save space on the github
 repository. You should be able to generate this directory yourself with higher resolution.