# Stage 4.7 — Official Source Verification (`10.17632/fwcj7stb8r.2`)

**Dataset Audited:** Rice Leaf Disease Image Samples (Sethy et al., Odisha, India)  
**Official Repository:** Mendeley Data — `https://data.mendeley.com/datasets/fwcj7stb8r/2` (`DOI: 10.17632/fwcj7stb8r.2`)  
**API Metadata Endpoint Checked:** `https://data.mendeley.com/public-api/datasets/fwcj7stb8r?version=2` & `/files?folder_id=root&version=2`

---

## 1. Verified Official Metadata

| Metadata Field | Verified Value (Mendeley Data API) |
|---|---|
| **Title** | `Rice Leaf Disease Image Samples` |
| **DOI** | `10.17632/fwcj7stb8r.2` (`status: allocated`) |
| **Version Audited** | Version `2` (`publish_date: 2024-07-18T16:02:23.086Z`) *(Version `1` published `2020-07-18T08:28:10.354Z`)* |
| **Contributor** | `prabira Kumar sethy` (`profile_id: c9668bfc-99b4-3a64-81e6-ce8def82bdce`) |
| **Institution** | `Sambalpur University` (`https://ror.org/04s222234`) |
| **Official License** | **`CC BY 4.0`** (`Creative Commons Attribution 4.0 International`, `http://creativecommons.org/licenses/by/4.0`) |
| **Primary Citation** | Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020). *Deep feature based rice leaf disease identification using support vector machine.* Computers and Electronics in Agriculture, 175, 105527. `doi:10.1016/j.compag.2020.105527` |
| **Official Inner Archive** | `Rice Leaf Disease Images.7z` (`179,355,409` bytes) |
| **Official Archive SHA-256** | `B2D5FBEF5A8EF6ADEFA04A83BE7EE5150091F412D40162ECDF9FD2B1B5E24AAF` |

---

## 2. Provenance & Embedded Metadata Audit

- **Published Origin Claim:** The accompanying 2020 paper (`Computers and Electronics in Agriculture`, 175, 105527) and Sambalpur University institutional record attribute image collection to paddy fields in **Sambalpur and Bargarh districts, western Odisha, India** (Secondary Indian region — explicitly **NOT** Andhra Pradesh or Telangana).
- **Embedded Image EXIF Verification (`432 / 5,932` images):**
  - `GPSInfo` tags present: **`0 / 5,932`** (no GPS coordinates are embedded in any image file).
  - Camera `Model` tags present: **`0 / 5,932`** (camera body metadata is stripped during `300×300` cropping/processing).
  - `Software` tags present: **`432` images**, all inside `Bacterialblight`, uniformly stamped **`Adobe Photoshop CC (Windows)`**, with `Orientation`, `DateTime`, and `ExifOffset` retained.
- **Provenance Distinction:** Geographic origin in western Odisha is **publication- and institution-documented**, rather than EXIF-GPS verified per image.

---

## 3. Official Mendeley Archive vs. Kaggle `archive2.zip` Comparison

| Comparison Dimension | Official Mendeley Download | Local Kaggle `archive2.zip` | Comparison Result |
|---|---|---|---|
| **Outer Downloaded Container** | `Rice Leaf Disease Image Samples.zip` (`179,406,894` B, `SHA-256: B15075716E917A5BB020F06F6FBEB6186913CF4F5C24639D51202F681DB76A48`) | `archive2.zip` (`204,777,417` B, `SHA-256: 128B0F0479721426045DDD7FE88C3FB7F4450B4972F8EE1755B52B2DD36C9303`) | **NOT byte-identical** (outer containers differ) |
| **Inner Dataset Archive** | `Rice Leaf Disease Images.7z` (`179,355,409` B, `SHA-256: B2D5FBEF5A8EF6ADEFA04A83BE7EE5150091F412D40162ECDF9FD2B1B5E24AAF`) | Unpacked directly into class directories in `.zip` | **NOT byte-identical** (`.7z` vs `.zip`) |
| **Extracted Files Count & Relative Paths** | `5,932` files (`Bacterialblight/`, `Blast/`, `Brownspot/`, `Tungro/`) | `5,932` files (identical folder & filenames) | **`5,932 / 5,932` paths match** (`0` missing, `0` extra) |
| **Individual Image File SHA-256 Comparison** | Verified via `os.walk` / `pathlib.rglob` | Verified against `Stage1/extracted/archive2_128B0F04` | **`5,932 / 5,932` (`100%`) BYTE-FOR-BYTE IDENTICAL** (`same_sha=5932`, `diff_sha=0`) |

**Key Conclusion:** While the container archives are **not byte-identical**, every single image file extracted from official Mendeley Version 2 (`10.17632/fwcj7stb8r.2`) is **cryptographically identical (`5,932 / 5,932` SHA-256 matches)** to Kaggle `archive2.zip`. Consequently, the `156` `RGBA` files and `1,138` intra-archive duplicate copies observed previously originate in the **official Mendeley release itself**, not from Kaggle re-encoding.
