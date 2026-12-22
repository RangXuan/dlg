# DLG: Distributed Local Guidance for High-Performance MAPF

The code repository of the paper "[Distributed Local Guidance for High-Performance MAPF](https://arxiv.org/abs/2612.12689)".

DLG accelerates Local Guidance (LG) for configuration-based multi-agent pathfinding (MAPF) through spatial decomposition and parallel computation. Building on [LG-LaCAM](https://github.com/allegorywrite/lg_lacam) and [LLLG](https://github.com/allegorywrite/lllg), it supports both one-shot and lifelong MAPF. DLG partitions agents into spatial groups and constructs guidance concurrently across CPU cores, synchronizing the results after each refinement round. This approach reduces the computational overhead of guidance construction while maintaining solution quality comparable to that of the original LG.

The paper will appear at AAMAS-27.

<table>
  <tr>
    <td align="center">
      <img alt="Voronoi decomposition" src="demo/dlg-voronoi.gif" width="100%"/> <p><b>Voronoi</b> — Voronoi decomposition.
      </p>
    </td>
    <td align="center">
      <img alt="Grid decomposition" src="demo/dlg-grid.gif" width="100%"/> <p><b>Grid</b> — Grid decomposition.
      </p>
    </td>
  </tr>
</table>
<p align="center">
  <i>Visualisation of 200 agents navigating the random-32-32-20.map using DLG with different decompositions.</i>
</p>

## Citation
If you find this work to be useful in your research, please consider citing:

```bibtex
@article{watanabe2026distributed,
  title={Distributed Local Guidance for High-Performance MAPF},
  author={Watanabe, Haruki and Okumura, Keisuke},
  journal={arXiv preprint arXiv:2612.12689},
  year={2026}
}
```

## Acknowledgements
Parts of this project are based on code from [LG-LaCAM](https://github.com/allegorywrite/lg_lacam) and [LLLG](https://github.com/allegorywrite/lllg).

We thank the original authors and contributors. Both projects are licensed under the MIT License.

## Building

All you need is [CMake](https://cmake.org/) (≥v3.16).
The code is written in C++(17).

First, clone this repo.

```sh
git clone {this repo}
```

This repo contains two types of MAPFs.
- One-shot MAPF
- Lifelong MAPF

Select either folder and build the project.

```sh
cmake -B build && make -C build -j4
```

## Usage

### Example (One-shot)
```sh
build/main -i assets/random-32-32-10-random-1.scen -m assets/random-32-32-10.map -N 400 -v 2 --lg --lg_parallel
```

The result will be saved in `build/result.txt`.

### Example (Lifelong)
```sh
build/main -i assets/random-32-32-10-random-1.scen -m assets/random-32-32-10.map -N 400 -v 2 --lg --lg_parallel --lacam_horizon 10 --lifelong -S 10
```

The result will be saved in `build/result.txt`.

### Help
You can find details of all parameters with:

```sh
build/main --help
```

## Notes

### install pre-commit for formatting

```sh
pre-commit install
```

### simple test

```sh
ctest --test-dir ./build
```
