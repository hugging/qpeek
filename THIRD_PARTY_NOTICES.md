# Third-Party Open-Source Notices

**qpeek** (`SPDX-License-Identifier: LicenseRef-AGPLNC-1.0`) incorporates unmodified permissively licensed third-party Rust and C/C++ libraries. Their upstream copyright notices and license terms remain in full force for their respective components:

---

## 1. HDF5 (`libhdf5`, BSD-3-Clause & UC LLNL Notice)

- **HDF5 (Hierarchical Data Format 5) Software Library and Utilities**
  - Copyright © 2006–2026 The HDF Group.
  - NCSA HDF5 Copyright © 1998–2006 The Board of Trustees of the University of Illinois. All rights reserved.
  - Licensed under the **3-Clause BSD License** (`https://opensource.org/licenses/bsd-3-clause`).
  - Rust bindings (`hdf5-metno`, `hdf5-metno-sys`): Licensed under **MIT OR Apache-2.0**.
- **UC LLNL Notice** (required for binary distributions incorporating HDF5):
  > This work was partially produced at the University of California, Lawrence Livermore National Laboratory (UC LLNL) under contract no. W-7405-ENG-48 (Contract 48) between the U.S. Department of Energy (DOE) and The Regents of the University of California (University) for the operation of UC LLNL.
  >
  > DISCLAIMER: THIS WORK WAS PREPARED AS AN ACCOUNT OF WORK SPONSORED BY AN AGENCY OF THE UNITED STATES GOVERNMENT. NEITHER THE UNITED STATES GOVERNMENT NOR THE UNIVERSITY OF CALIFORNIA NOR ANY OF THEIR EMPLOYEES, MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY OR RESPONSIBILITY FOR THE ACCURACY, COMPLETENESS, OR USEFULNESS OF ANY INFORMATION, APPARATUS, PRODUCT, OR PROCESS DISCLOSED, OR REPRESENTS THAT ITS USE WOULD NOT INFRINGE PRIVATELY-OWNED RIGHTS. REFERENCE HEREIN TO ANY SPECIFIC COMMERCIAL PRODUCTS, PROCESS, OR SERVICE BY TRADE NAME, TRADEMARK, MANUFACTURER, OR OTHERWISE, DOES NOT NECESSARILY CONSTITUTE OR IMPLY ITS ENDORSEMENT, RECOMMENDATION, OR FAVORING BY THE UNITED STATES GOVERNMENT OR THE UNIVERSITY OF CALIFORNIA. THE VIEWS AND OPINIONS OF AUTHORS EXPRESSED HEREIN DO NOT NECESSARILY STATE OR REFLECT THOSE OF THE UNITED STATES GOVERNMENT OR THE UNIVERSITY OF CALIFORNIA, AND SHALL NOT BE USED FOR ADVERTISING OR PRODUCT ENDORSEMENT PURPOSES.

---

## 2. Compression Libraries (BSD / MIT / Zlib)

- **Zstandard (`zstd`, `zstd-sys`)** — Copyright © Meta Platforms, Inc. and affiliates. Licensed under **BSD-3-Clause** (and/or `BSD-2-Clause`).
- **C-Blosc (`blosc-src`)** — Copyright © 2009–2018 Francesc Alted, 2019+ The Blosc Development Team. Licensed under **BSD-3-Clause**.
- **liblzf (`lzf-sys`)** — Copyright © 2000–2009 Marc Alexander Lehmann. Elected under the **2-Clause BSD License** (`lzf-sys` wrapper licensed under **MIT**).
- **LZ4 (`lz4-sys`, `lz4_flex`)** — Copyright © Yann Collet (`BSD-2-Clause` / `MIT`).
- **Snappy (`snappy_src`, `snap`)** — Copyright © Google Inc. Licensed under **BSD-3-Clause**.
- **zlib / miniz_oxide / flate2** — Copyright © Jean-loup Gailly and Mark Adler (`Zlib`), `miniz_oxide` / `flate2` licensed under **MIT OR Apache-2.0 OR Zlib**.

---

## 3. Columnar, Database, Encoding & UI Frameworks (Apache-2.0 / MIT / BSD / ISC / Boost-1.0)

- **GPUI, gpui-component, gpui-base, gpui-kit** — Copyright © Zed Industries, Inc. and Longbridge / gpui-kit contributors. Licensed under **Apache-2.0** (embedded Lucide SVG icons licensed under **ISC**).
- **Apache Arrow & Apache Parquet (`arrow-*`, `parquet`)** — Copyright © The Apache Software Foundation. Licensed under **Apache-2.0** (`arrow-array` **Apache-2.0 AND MIT**).
- **SQLite & SQLite3MultipleCiphers (`sqlite3mc-src`)** — SQLite is in the **Public Domain**; SQLite3MultipleCiphers Copyright © Ulrich Telle and contributors, licensed under **MIT** (bundled cipher primitives under **MIT / CC0-1.0 / Unlicense / Apache-2.0**).
- **DuckDB (`plugins\duckdb.dll`, Full edition optional dynamic plugin)** — Copyright © DuckDB Foundation and contributors. Licensed under **MIT**.
- **encoding_rs** — Copyright © Mozilla Foundation. Licensed under **(Apache-2.0 OR MIT) AND BSD-3-Clause**.
- **xxhash-rust & ryu** — Licensed under **Boost Software License 1.0 (`BSL-1.0`)** / **Apache-2.0**.
- **serde, serde_json, memchr, crossbeam-channel, thiserror, bytes** — Licensed under **MIT OR Apache-2.0**.
