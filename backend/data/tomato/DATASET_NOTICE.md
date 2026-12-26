# Tomato dataset (15 classes)

Resized copies (max 384 px) of public photos, with fixed train/val/test splits in `splits.json`.

| Source | Files here (prefix) | Licence |
|---|---|---|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | `pv__` | CC BY-SA 3.0 (Hughes & Salathé 2015). These copies are shared under the same licence. |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | `pd__` | CC BY 4.0 (Singh et al. 2020). Resized. |
| [Tomato-Village](https://github.com/mamta-joshi-gehlot/Tomato-Village) | `tv__` | **No licence is stated in the source repository.** Copies are included for reproducibility of this academic project; if the authors object, they will be removed. Cite the authors when you use them. |

`tomato_village_manifest.csv` lists the Tomato-Village files (class and split). `python -m ml.prepare_tomato` (see `TOMATO.md`) rebuilds the whole dataset from the three source repositories.
