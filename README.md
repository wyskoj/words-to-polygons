# From Words to Polygons

Turns PLSS legal descriptions (metes and bounds, aliquot parts) into shapefiles with a fine-tuned RoBERTa NER model.

## Install

Install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU, then:

```
pip install -r requirements.txt -r requirements-ner.txt
```

## Train

```
python ner/prep_data.py
python ner/train_final.py
```

The model is saved to `models/final_all` (about 20 minutes on an 8 GB GPU).

## Run

Label a description:

```
python ner/predict.py "Commencing at the NE corner of Section 5, T2N, R3W; thence South 89 degrees West 100 feet ..."
```

Make a shapefile from a text file (`--state` sets the state if the text does not name one):

```
python georeference/run_end_to_end.py --text-file description.txt --state ID --out out/parcels.shp
```
