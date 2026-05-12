# Parallel and Distributed Computing — Coursework

## Overview

Coursework on **parallel algorithms** and **GPU-style** programming, including **OpenCL** kernels and related labs or a term project folder.

## Technologies

C / C++ (host code, per lab) · OpenCL (`.cl` kernels) · Course-specific build tools

## Features

- `opencl_assignment/` — vector gather/scatter style exercises (`gatherv_kernel.cl`, `scatterv_kernel.cl`)  
- `Project/` — consolidated project work when present  
- Additional folders (`CL`, etc.) per semester layout  

## How to run

**OpenCL labs (example path):**

1. Install an **OpenCL SDK** and runtime for your GPU/CPU vendor.  
2. Use the host program provided in each lab subfolder (compile with the vendor’s instructions—flags vary widely).  
3. Run the executable from the directory that can find the `.cl` source at the expected relative path.

Because build steps are **vendor-specific**, follow the **lab PDF** or Makefile inside each assignment folder when available.

## Learning outcomes

- Translated **parallel patterns** (data movement, workgroups) into **kernel code**  
- Reasoned about **occupancy**, memory coalescing, and host/device synchronization at a basic level  
- Compared **CPU threads** vs **data-parallel** execution for the same problem size  
