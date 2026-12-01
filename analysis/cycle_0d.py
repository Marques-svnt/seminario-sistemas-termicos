"""0D thermodynamic analysis of the R-134a vapor-compression cycle and 2D evaporator coupling.

Implements genuine linear/bilinear interpolation over Çengel & Boles (7th ed.) Appendix 1
R-134a tables (Tables A-11, A-12, and A-13), solves Exemplo 11-2 at full floating-point
precision, checks First Law and COP identities, performs parametric Carnot vs. ideal/real
vapor-compression sweeps, and computes the 0D-to-2D laminar evaporator boundary-condition
coupling contract.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame, Series
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Çengel & Boles (7th ed.) Appendix 1 — R-134a Reference Tables
# ---------------------------------------------------------------------------

# Table A-11: Saturated R-134a — Temperature Table
# Columns: (T_C, P_sat_kPa, v_f, v_g, h_f, h_fg, h_g, s_f, s_fg, s_g)
TABLE_A11: tuple[tuple[float, ...], ...] = (
    (-40.0, 51.25, 0.0007054, 0.36081, 0.000, 225.86, 225.86, 0.00000, 0.96866, 0.96866),
    (-38.0, 56.86, 0.0007083, 0.32732, 2.515, 224.61, 227.12, 0.01072, 0.95511, 0.96584),
    (-36.0, 62.95, 0.0007112, 0.29751, 5.037, 223.35, 228.39, 0.02138, 0.94176, 0.96315),
    (-34.0, 69.56, 0.0007142, 0.27090, 7.566, 222.09, 229.65, 0.03199, 0.92859, 0.96058),
    (-32.0, 76.71, 0.0007172, 0.24711, 10.10, 220.81, 230.91, 0.04253, 0.91560, 0.95813),
    (-30.0, 84.43, 0.0007203, 0.22580, 12.65, 219.52, 232.17, 0.05301, 0.90278, 0.95579),
    (-28.0, 92.76, 0.0007234, 0.20666, 15.20, 218.22, 233.43, 0.06344, 0.89012, 0.95356),
    (-26.0, 101.73, 0.0007265, 0.18946, 17.76, 216.92, 234.68, 0.07382, 0.87762, 0.95144),
    (-24.0, 111.37, 0.0007297, 0.17395, 20.33, 215.59, 235.92, 0.08414, 0.86527, 0.94941),
    (-22.0, 121.72, 0.0007329, 0.15995, 22.91, 214.26, 237.17, 0.09441, 0.85307, 0.94748),
    (-20.0, 132.82, 0.0007362, 0.14729, 25.49, 212.91, 238.41, 0.10463, 0.84101, 0.94564),
    (-18.0, 144.69, 0.0007396, 0.13583, 28.09, 211.55, 239.64, 0.11481, 0.82908, 0.94389),
    (-16.0, 157.38, 0.0007430, 0.12542, 30.69, 210.18, 240.87, 0.12493, 0.81729, 0.94222),
    (-14.0, 170.93, 0.0007464, 0.11597, 33.30, 208.79, 242.09, 0.13501, 0.80561, 0.94063),
    (-12.0, 185.37, 0.0007499, 0.10736, 35.92, 207.38, 243.30, 0.14504, 0.79406, 0.93911),
    (-10.0, 200.74, 0.0007535, 0.099516, 38.55, 205.96, 244.51, 0.15504, 0.78263, 0.93766),
    (-8.0, 217.08, 0.0007571, 0.092352, 41.19, 204.52, 245.72, 0.16498, 0.77130, 0.93629),
    (-6.0, 234.44, 0.0007608, 0.085802, 43.84, 203.07, 246.91, 0.17489, 0.76008, 0.93497),
    (-4.0, 252.85, 0.0007646, 0.079804, 46.50, 201.60, 248.10, 0.18476, 0.74896, 0.93372),
    (-2.0, 272.36, 0.0007684, 0.074304, 49.17, 200.11, 249.28, 0.19459, 0.73794, 0.93253),
    (0.0, 293.01, 0.0007723, 0.069255, 51.86, 198.60, 250.45, 0.20439, 0.72701, 0.93139),
    (2.0, 314.84, 0.0007763, 0.064612, 54.55, 197.07, 251.61, 0.21415, 0.71616, 0.93031),
    (4.0, 337.90, 0.0007804, 0.060338, 57.25, 195.51, 252.77, 0.22387, 0.70540, 0.92927),
    (6.0, 362.23, 0.0007845, 0.056398, 59.97, 193.94, 253.91, 0.23356, 0.69471, 0.92828),
    (8.0, 387.88, 0.0007887, 0.052762, 62.69, 192.35, 255.04, 0.24323, 0.68410, 0.92733),
    (10.0, 414.89, 0.0007930, 0.049403, 65.43, 190.73, 256.16, 0.25286, 0.67356, 0.92641),
    (12.0, 443.31, 0.0007975, 0.046295, 68.18, 189.09, 257.27, 0.26246, 0.66308, 0.92554),
    (14.0, 473.19, 0.0008020, 0.043417, 70.95, 187.42, 258.37, 0.27204, 0.65266, 0.92470),
    (16.0, 504.58, 0.0008066, 0.040748, 73.73, 185.73, 259.46, 0.28159, 0.64230, 0.92389),
    (18.0, 537.52, 0.0008113, 0.038271, 76.52, 184.01, 260.53, 0.29112, 0.63198, 0.92310),
    (20.0, 572.07, 0.0008161, 0.035969, 79.32, 182.27, 261.59, 0.30063, 0.62172, 0.92234),
    (22.0, 608.27, 0.0008210, 0.033828, 82.14, 180.49, 262.64, 0.31011, 0.61149, 0.92160),
    (24.0, 646.18, 0.0008261, 0.031834, 84.98, 178.69, 263.67, 0.31958, 0.60130, 0.92088),
    (26.0, 685.84, 0.0008313, 0.029976, 87.83, 176.85, 264.68, 0.32903, 0.59115, 0.92018),
    (28.0, 727.31, 0.0008366, 0.028242, 90.69, 174.99, 265.68, 0.33846, 0.58102, 0.91948),
    (30.0, 770.64, 0.0008421, 0.026622, 93.58, 173.08, 266.66, 0.34789, 0.57091, 0.91879),
    (32.0, 815.89, 0.0008478, 0.025108, 96.48, 171.14, 267.62, 0.35730, 0.56082, 0.91811),
    (34.0, 863.11, 0.0008536, 0.023691, 99.40, 169.17, 268.57, 0.36670, 0.55074, 0.91743),
    (36.0, 912.35, 0.0008595, 0.022364, 102.33, 167.16, 269.49, 0.37609, 0.54066, 0.91675),
    (38.0, 963.68, 0.0008657, 0.021119, 105.29, 165.10, 270.39, 0.38548, 0.53058, 0.91606),
    (40.0, 1017.1, 0.0008720, 0.019952, 108.26, 163.00, 271.27, 0.39486, 0.52049, 0.91536),
    (42.0, 1072.8, 0.0008786, 0.018855, 111.26, 160.86, 272.12, 0.40425, 0.51039, 0.91464),
    (44.0, 1130.7, 0.0008854, 0.017824, 114.28, 158.67, 272.95, 0.41363, 0.50027, 0.91391),
    (46.0, 1191.0, 0.0008924, 0.016853, 117.32, 156.43, 273.75, 0.42302, 0.49012, 0.91315),
    (48.0, 1253.6, 0.0008996, 0.015939, 120.39, 154.14, 274.53, 0.43242, 0.47993, 0.91236),
    (52.0, 1386.2, 0.0009150, 0.014265, 126.59, 149.39, 275.98, 0.45126, 0.45941, 0.91067),
    (56.0, 1529.1, 0.0009317, 0.012771, 132.91, 144.38, 277.30, 0.47018, 0.43863, 0.90880),
    (60.0, 1682.8, 0.0009498, 0.011434, 139.36, 139.10, 278.46, 0.48920, 0.41749, 0.90669),
    (65.0, 1891.0, 0.0009750, 0.009950, 147.62, 132.02, 279.64, 0.51320, 0.39039, 0.90359),
    (70.0, 2118.2, 0.0010037, 0.008642, 156.13, 124.32, 280.46, 0.53755, 0.36227, 0.89982),
    (75.0, 2365.8, 0.0010372, 0.007480, 164.98, 115.85, 280.82, 0.56241, 0.33272, 0.89512),
    (80.0, 2635.3, 0.0010772, 0.006436, 174.24, 106.35, 280.59, 0.58800, 0.30111, 0.88912),
    (85.0, 2928.2, 0.0011270, 0.005486, 184.07, 95.44, 279.51, 0.61473, 0.26644, 0.88117),
    (90.0, 3246.9, 0.0011932, 0.004599, 194.76, 82.35, 277.11, 0.64336, 0.22674, 0.87010),
    (95.0, 3594.1, 0.0012933, 0.003726, 207.05, 65.21, 272.26, 0.67578, 0.17711, 0.85289),
    (100.0, 3975.1, 0.0015269, 0.002630, 224.79, 33.58, 258.37, 0.72217, 0.08999, 0.81215),
)

# Table A-12: Saturated R-134a — Pressure Table
# Columns: (P_kPa, T_sat_C, v_f, v_g, h_f, h_fg, h_g, s_f, s_fg, s_g)
TABLE_A12: tuple[tuple[float, ...], ...] = (
    (60.0, -36.95, 0.0007098, 0.31121, 3.841, 223.95, 227.79, 0.01634, 0.94807, 0.96441),
    (70.0, -33.87, 0.0007144, 0.26929, 7.730, 222.00, 229.73, 0.03267, 0.92775, 0.96042),
    (80.0, -31.13, 0.0007185, 0.23753, 11.21, 220.25, 231.46, 0.04711, 0.90999, 0.95710),
    (90.0, -28.65, 0.0007223, 0.21263, 14.37, 218.65, 233.02, 0.06008, 0.89419, 0.95427),
    (100.0, -26.37, 0.0007259, 0.19254, 17.28, 217.16, 234.44, 0.07188, 0.87995, 0.95183),
    (120.0, -22.32, 0.0007324, 0.16212, 22.49, 214.48, 236.97, 0.09275, 0.85503, 0.94779),
    (140.0, -18.77, 0.0007383, 0.14014, 27.08, 212.08, 239.16, 0.11087, 0.83368, 0.94456),
    (160.0, -15.60, 0.0007437, 0.12348, 31.21, 209.90, 241.11, 0.12693, 0.81496, 0.94190),
    (180.0, -12.73, 0.0007487, 0.11041, 34.97, 207.90, 242.86, 0.14139, 0.79826, 0.93965),
    (200.0, -10.09, 0.0007533, 0.099867, 38.43, 206.03, 244.46, 0.15457, 0.78316, 0.93773),
    (240.0, -5.38, 0.0007620, 0.083897, 44.66, 202.62, 247.28, 0.17794, 0.75664, 0.93458),
    (280.0, -1.25, 0.0007699, 0.072352, 50.18, 199.54, 249.72, 0.19829, 0.73381, 0.93210),
    (320.0, 2.46, 0.0007772, 0.063604, 55.16, 196.71, 251.88, 0.21637, 0.71369, 0.93006),
    (360.0, 5.82, 0.0007841, 0.056738, 59.72, 194.08, 253.81, 0.23270, 0.69566, 0.92836),
    (400.0, 8.91, 0.0007907, 0.051201, 63.94, 191.62, 255.55, 0.24761, 0.67929, 0.92691),
    (450.0, 12.46, 0.0007985, 0.045619, 68.81, 188.71, 257.53, 0.26465, 0.66069, 0.92535),
    (500.0, 15.71, 0.0008059, 0.041118, 73.33, 185.98, 259.30, 0.28023, 0.64377, 0.92400),
    (550.0, 18.73, 0.0008130, 0.037408, 77.54, 183.38, 260.92, 0.29461, 0.62821, 0.92282),
    (600.0, 21.55, 0.0008199, 0.034295, 81.51, 180.90, 262.40, 0.30799, 0.61378, 0.92177),
    (650.0, 24.20, 0.0008266, 0.031646, 85.26, 178.51, 263.77, 0.32051, 0.60030, 0.92081),
    (700.0, 26.69, 0.0008331, 0.029361, 88.82, 176.21, 265.03, 0.33230, 0.58763, 0.91994),
    (750.0, 29.06, 0.0008395, 0.027371, 92.22, 173.98, 266.20, 0.34345, 0.57567, 0.91912),
    (800.0, 31.31, 0.0008458, 0.025621, 95.47, 171.82, 267.29, 0.35404, 0.56431, 0.91835),
    (850.0, 33.45, 0.0008520, 0.024069, 98.60, 169.71, 268.31, 0.36413, 0.55349, 0.91762),
    (900.0, 35.51, 0.0008580, 0.022683, 101.61, 167.66, 269.26, 0.37377, 0.54315, 0.91692),
    (950.0, 37.48, 0.0008641, 0.021438, 104.51, 165.64, 270.15, 0.38301, 0.53323, 0.91624),
    (1000.0, 39.37, 0.0008700, 0.020313, 107.32, 163.67, 270.99, 0.39189, 0.52368, 0.91558),
    (1200.0, 46.29, 0.0008934, 0.016715, 117.77, 156.10, 273.87, 0.42441, 0.48863, 0.91303),
    (1400.0, 52.40, 0.0009166, 0.014107, 127.22, 148.90, 276.12, 0.45315, 0.45734, 0.91050),
    (1600.0, 57.88, 0.0009400, 0.012123, 135.93, 141.93, 277.86, 0.47911, 0.42873, 0.90784),
    (1800.0, 62.87, 0.0009639, 0.010559, 144.07, 135.11, 279.17, 0.50294, 0.40204, 0.90498),
    (2000.0, 67.45, 0.0009886, 0.009288, 151.76, 128.33, 280.09, 0.52509, 0.37675, 0.90184),
    (2500.0, 77.54, 0.0010566, 0.006936, 169.63, 111.16, 280.79, 0.57531, 0.31695, 0.89226),
    (3000.0, 86.16, 0.0011406, 0.005275, 186.46, 92.63, 279.09, 0.62118, 0.25776, 0.87894),
)

# Table A-13: Superheated R-134a Vapor
# Mapping: P_MPa -> tuple of (T_C, v_m3_kg, h_kJ_kg, s_kJ_kgK), starting at T_sat(P)
TABLE_A13: dict[float, tuple[tuple[float, float, float, float], ...]] = {
    0.06: (
        (-36.95, 0.31121, 227.79, 0.9644),
        (-20.0, 0.33608, 240.76, 1.0174),
        (-10.0, 0.35048, 248.58, 1.0477),
        (0.0, 0.36476, 256.54, 1.0774),
        (10.0, 0.37893, 264.66, 1.1066),
        (20.0, 0.39302, 272.94, 1.1353),
        (30.0, 0.40705, 281.37, 1.1636),
        (40.0, 0.42102, 289.97, 1.1915),
        (50.0, 0.43495, 298.74, 1.2191),
        (60.0, 0.44883, 307.66, 1.2463),
    ),
    0.10: (
        (-26.37, 0.19254, 234.44, 0.9518),
        (-20.0, 0.19841, 239.50, 0.9721),
        (-10.0, 0.20743, 247.49, 1.0030),
        (0.0, 0.21630, 255.58, 1.0332),
        (10.0, 0.22506, 263.81, 1.0628),
        (20.0, 0.23373, 272.17, 1.0918),
        (30.0, 0.24233, 280.68, 1.1203),
        (40.0, 0.25088, 289.34, 1.1484),
        (50.0, 0.25937, 298.16, 1.1762),
        (60.0, 0.26783, 307.13, 1.2035),
    ),
    0.14: (
        (-18.77, 0.14014, 239.16, 0.9446),
        (-10.0, 0.14605, 246.36, 0.9724),
        (0.0, 0.15263, 254.60, 1.0031),
        (10.0, 0.15908, 262.93, 1.0331),
        (20.0, 0.16544, 271.38, 1.0624),
        (30.0, 0.17172, 279.97, 1.0912),
        (40.0, 0.17794, 288.70, 1.1195),
        (50.0, 0.18412, 297.57, 1.1474),
        (60.0, 0.19025, 306.59, 1.1749),
    ),
    0.18: (
        (-12.73, 0.11041, 242.86, 0.9397),
        (-10.0, 0.11189, 245.16, 0.9484),
        (0.0, 0.11722, 253.58, 0.9798),
        (10.0, 0.12240, 262.04, 1.0102),
        (20.0, 0.12748, 270.59, 1.0399),
        (30.0, 0.13248, 279.25, 1.0690),
        (40.0, 0.13741, 288.05, 1.0975),
        (50.0, 0.14230, 296.98, 1.1256),
        (60.0, 0.14715, 306.05, 1.1532),
    ),
    0.20: (
        (-10.09, 0.09987, 244.46, 0.9377),
        (-10.0, 0.09991, 244.54, 0.9380),
        (0.0, 0.10481, 253.05, 0.9698),
        (10.0, 0.10955, 261.58, 1.0004),
        (20.0, 0.11418, 270.18, 1.0303),
        (30.0, 0.11874, 278.89, 1.0595),
        (40.0, 0.12322, 287.72, 1.0882),
        (50.0, 0.12766, 296.68, 1.1163),
        (60.0, 0.13206, 305.78, 1.1441),
    ),
    0.24: (
        (-5.38, 0.08390, 247.28, 0.9346),
        (0.0, 0.08617, 251.97, 0.9519),
        (10.0, 0.09026, 260.65, 0.9831),
        (20.0, 0.09423, 269.36, 1.0134),
        (30.0, 0.09812, 278.16, 1.0429),
        (40.0, 0.10193, 287.06, 1.0718),
        (50.0, 0.10570, 296.08, 1.1001),
        (60.0, 0.10942, 305.23, 1.1280),
    ),
    0.28: (
        (-1.25, 0.07235, 249.72, 0.9321),
        (0.0, 0.07282, 250.83, 0.9362),
        (10.0, 0.07646, 259.68, 0.9680),
        (20.0, 0.07997, 268.52, 0.9987),
        (30.0, 0.08338, 277.41, 1.0285),
        (40.0, 0.08672, 286.38, 1.0576),
        (50.0, 0.09000, 295.47, 1.0862),
        (60.0, 0.09324, 304.67, 1.1142),
    ),
    0.32: (
        (2.46, 0.06360, 251.88, 0.9301),
        (10.0, 0.06609, 258.69, 0.9544),
        (20.0, 0.06925, 267.66, 0.9856),
        (30.0, 0.07231, 276.65, 1.0157),
        (40.0, 0.07530, 285.70, 1.0451),
        (50.0, 0.07823, 294.85, 1.0739),
        (60.0, 0.08111, 304.11, 1.1021),
    ),
    0.40: (
        (8.91, 0.051201, 255.55, 0.9269),
        (10.0, 0.051506, 256.58, 0.9305),
        (20.0, 0.054213, 265.86, 0.9628),
        (30.0, 0.056796, 275.07, 0.9937),
        (40.0, 0.059292, 284.30, 1.0236),
        (50.0, 0.061724, 293.59, 1.0528),
        (60.0, 0.064104, 302.96, 1.0814),
    ),
    0.50: (
        (15.71, 0.041118, 259.30, 0.9240),
        (20.0, 0.042115, 263.46, 0.9383),
        (30.0, 0.044338, 273.01, 0.9703),
        (40.0, 0.046456, 282.48, 1.0011),
        (50.0, 0.048499, 291.96, 1.0309),
        (60.0, 0.050485, 301.50, 1.0599),
        (70.0, 0.052427, 311.10, 1.0883),
    ),
    0.60: (
        (21.55, 0.034295, 262.40, 0.9218),
        (30.0, 0.035984, 270.81, 0.9499),
        (40.0, 0.037865, 280.58, 0.9816),
        (50.0, 0.039659, 290.28, 1.0121),
        (60.0, 0.041389, 299.98, 1.0417),
        (70.0, 0.043069, 309.73, 1.0705),
    ),
    0.70: (
        (26.69, 0.029361, 265.03, 0.9199),
        (30.0, 0.029966, 268.45, 0.9313),
        (40.0, 0.031696, 278.57, 0.9641),
        (50.0, 0.033322, 288.53, 0.9954),
        (60.0, 0.034875, 298.42, 1.0256),
        (70.0, 0.036373, 308.33, 1.0549),
    ),
    0.80: (
        (31.31, 0.025621, 267.29, 0.9183),
        (40.0, 0.027035, 276.45, 0.9480),
        (50.0, 0.028547, 286.69, 0.9802),
        (60.0, 0.029973, 296.81, 1.0110),
        (70.0, 0.031340, 306.88, 1.0408),
        (80.0, 0.032659, 316.97, 1.0698),
        (90.0, 0.033941, 327.10, 1.0981),
    ),
    0.90: (
        (35.51, 0.022683, 269.26, 0.9169),
        (40.0, 0.023375, 274.17, 0.9327),
        (50.0, 0.024809, 284.77, 0.9660),
        (60.0, 0.026146, 295.13, 0.9976),
        (70.0, 0.027413, 305.39, 1.0280),
        (80.0, 0.028630, 315.63, 1.0574),
    ),
    1.00: (
        (39.37, 0.020313, 270.99, 0.9156),
        (40.0, 0.020406, 271.71, 0.9179),
        (50.0, 0.021796, 282.74, 0.9525),
        (60.0, 0.023068, 293.38, 0.9850),
        (70.0, 0.024261, 303.85, 1.0160),
        (80.0, 0.025398, 314.25, 1.0458),
    ),
    1.20: (
        (46.29, 0.016715, 273.87, 0.9130),
        (50.0, 0.017201, 278.27, 0.9267),
        (60.0, 0.018404, 289.64, 0.9614),
        (70.0, 0.019502, 300.61, 0.9938),
        (80.0, 0.020529, 311.39, 1.0248),
    ),
    1.40: (
        (52.40, 0.014107, 276.12, 0.9105),
        (60.0, 0.015005, 285.47, 0.9389),
        (70.0, 0.016060, 297.10, 0.9733),
        (80.0, 0.017023, 308.34, 1.0056),
        (90.0, 0.017923, 319.37, 1.0364),
    ),
    1.60: (
        (57.88, 0.012123, 277.86, 0.9078),
        (60.0, 0.012372, 280.69, 0.9163),
        (70.0, 0.013430, 293.25, 0.9535),
        (80.0, 0.014362, 305.07, 0.9875),
        (90.0, 0.015215, 316.52, 1.0194),
    ),
}


# ---------------------------------------------------------------------------
# Pydantic Input / Output Contracts
# ---------------------------------------------------------------------------


class CycleInputConfig(BaseModel):
    """Validated thermodynamic input conditions for the 0D R-134a cycle."""

    refrigerant: Literal["R-134a"] = Field(
        default="R-134a", description="Working fluid identifier."
    )
    mass_flow_kg_s: float = Field(
        default=0.05, gt=0.0, le=100.0, description="Refrigerant mass flow rate in kg/s."
    )
    P1_MPa: float = Field(default=0.14, ge=0.06, le=3.0, description="Compressor suction pressure.")
    T1_C: float = Field(default=-10.0, ge=-40.0, le=100.0, description="Compressor suction temp.")
    P2_MPa: float = Field(
        default=0.80, ge=0.06, le=3.0, description="Compressor discharge pressure."
    )
    T2_C: float = Field(default=50.0, ge=-40.0, le=180.0, description="Compressor discharge temp.")
    P3_MPa: float = Field(default=0.72, ge=0.06, le=3.0, description="Condenser outlet pressure.")
    T3_C: float = Field(default=26.0, ge=-40.0, le=100.0, description="Condenser outlet temp.")
    P4_MPa: float = Field(default=0.15, ge=0.06, le=3.0, description="Evaporator inlet pressure.")

    @model_validator(mode="after")
    def validate_pressure_hierarchy(self) -> CycleInputConfig:
        """Enforce physical compression/expansion pressure ordering."""
        if self.P2_MPa <= self.P1_MPa:
            raise ValueError(
                f"Discharge pressure P2 ({self.P2_MPa} MPa) must exceed P1 ({self.P1_MPa} MPa)."
            )
        if self.P3_MPa <= self.P4_MPa:
            raise ValueError(
                f"Condenser exit P3 ({self.P3_MPa} MPa) must exceed P4 ({self.P4_MPa} MPa)."
            )
        if self.T2_C <= self.T1_C:
            raise ValueError(
                f"Discharge temp T2 ({self.T2_C} °C) must exceed suction T1 ({self.T1_C} °C)."
            )
        return self


class EvaporatorCouplingConfig(BaseModel):
    """Validated geometric and air-side parameters for the 0D-to-2D evaporator coupling."""

    N_channels: int = Field(default=150, gt=0, description="Number of parallel air channels.")
    H_m: float = Field(default=0.004, gt=0.0, description="Channel gap height in m.")
    W_m: float = Field(default=0.50, gt=0.0, description="Channel spanwise width in m.")
    L_m: float = Field(default=0.35, gt=0.0, description="Channel streamwise length in m.")
    U_in_m_s: float = Field(default=1.80, gt=0.0, description="Uniform inlet air velocity in m/s.")
    T_in_K: float = Field(default=298.15, gt=0.0, description="Inlet air temperature in K.")
    rho_kg_m3: float = Field(default=1.204, gt=0.0, description="Constant air density in kg/m³.")
    cp_J_kgK: float = Field(default=1006.0, gt=0.0, description="Constant air cp in J/(kg·K).")
    mu_Pa_s: float = Field(default=1.81e-5, gt=0.0, description="Dynamic viscosity in Pa·s.")
    Pr: float = Field(default=0.713, gt=0.0, description="Air Prandtl number.")
    Nu_fd: float = Field(
        default=5.385,
        gt=0.0,
        description="Fully developed laminar Nusselt (parallel plates, 1 wall q'', 1 adiabatic).",
    )


class PerformanceMetrics(BaseModel):
    """Full-precision thermodynamic performance summary."""

    Q_dot_L_kW: float = Field(gt=0.0)
    W_dot_comp_kW: float = Field(gt=0.0)
    Q_dot_H_kW: float = Field(gt=0.0)
    eta_C: float = Field(gt=0.0, le=1.0)
    eta_C_textbook_h2s_rounded: float = Field(gt=0.0, le=1.0)
    COP_R: float = Field(gt=0.0)
    COP_BC: float = Field(gt=1.0)
    first_law_residual_kW: float
    cop_identity_residual: float


class CouplingOutput(BaseModel):
    """0D-to-2D evaporator coupling parameters matching PROJECT.md Interface Contracts."""

    N_channels: int = Field(gt=0)
    H_m: float = Field(gt=0.0)
    D_h_m: float = Field(gt=0.0)
    W_m: float = Field(gt=0.0)
    L_m: float = Field(gt=0.0)
    U_in_m_s: float = Field(gt=0.0)
    T_in_K: float = Field(gt=0.0)
    T_in_C: float
    rho_kg_m3: float = Field(gt=0.0)
    cp_J_kgK: float = Field(gt=0.0)
    mu_Pa_s: float = Field(gt=0.0)
    Pr: float = Field(gt=0.0)
    k_W_mK: float = Field(gt=0.0)
    Re_H: float = Field(gt=0.0)
    Re_Dh: float = Field(gt=0.0)
    m_dot_channel_kg_s: float = Field(gt=0.0)
    m_dot_total_kg_s: float = Field(gt=0.0)
    DeltaT_air_0D_K: float = Field(gt=0.0)
    T_out_0D_K: float = Field(gt=0.0)
    T_out_0D_C: float
    A_channel_m2: float = Field(gt=0.0)
    A_total_m2: float = Field(gt=0.0)
    Q_channel_W: float = Field(gt=0.0)
    q_wall_W_m2: float = Field(lt=0.0)
    L_h_m: float = Field(gt=0.0)
    L_t_m: float = Field(gt=0.0)
    h_fd_W_m2K: float = Field(gt=0.0)
    DeltaP_fd_Pa: float = Field(gt=0.0)
    T_wall_min_analytical_K: float = Field(gt=0.0)
    T_wall_min_analytical_C: float


# ---------------------------------------------------------------------------
# Pandera DataFrame Contract
# ---------------------------------------------------------------------------


class ThermodynamicStatesSchema(pa.DataFrameModel):
    """Runtime Pandera schema validating the 5 thermodynamic states (1, 2s, 2, 3, 4)."""

    state_id: Series[str] = pa.Field(isin=["1", "2s", "2", "3", "4"])
    P_MPa: Series[float] = pa.Field(gt=0.0)
    T_C: Series[float] = pa.Field(ge=-273.15)
    T_sat_C: Series[float] = pa.Field(ge=-273.15)
    h_kJ_kg: Series[float] = pa.Field(ge=-50.0)
    s_kJ_kgK: Series[float] = pa.Field(ge=0.0)
    phase: Series[str] = pa.Field(
        isin=[
            "superheated_vapor",
            "subcooled_liquid",
            "two_phase",
            "saturated_liquid",
            "saturated_vapor",
        ]
    )
    quality: Series[float] = pa.Field(nullable=True, ge=0.0, le=1.0)
    DeltaT_sup_C: Series[float] = pa.Field(ge=0.0)
    DeltaT_sub_C: Series[float] = pa.Field(ge=0.0)

    class Config:
        """Pandera schema configuration."""

        strict = True
        coerce = True


# ---------------------------------------------------------------------------
# Interpolation & Table Lookup Routines
# ---------------------------------------------------------------------------


def linear_interpolate(x: float, x_vals: list[float], y_vals: list[float]) -> float:
    """Performs piecewise linear interpolation on monotonically increasing x_vals.

    Args:
        x: Query coordinate.
        x_vals: Strictly increasing sequence of table coordinates.
        y_vals: Corresponding dependent property values.

    Returns:
        Linearly interpolated value at x.

    Raises:
        ValueError: If x is outside [x_vals[0], x_vals[-1]] or arrays mismatch.
    """
    if len(x_vals) != len(y_vals) or len(x_vals) < 2:
        raise ValueError("Interpolation arrays must share length >= 2.")
    if x < x_vals[0] or x > x_vals[-1]:
        raise ValueError(f"Query x={x} is outside table bounds [{x_vals[0]}, {x_vals[-1]}].")

    for idx in range(len(x_vals) - 1):
        x0, x1 = x_vals[idx], x_vals[idx + 1]
        if x1 <= x0:
            raise ValueError("x_vals must be strictly increasing.")
        if x0 <= x <= x1:
            if x == x0:
                return float(y_vals[idx])
            if x == x1:
                return float(y_vals[idx + 1])
            frac = (x - x0) / (x1 - x0)
            return float(y_vals[idx] + frac * (y_vals[idx + 1] - y_vals[idx]))

    return float(y_vals[-1])


def lookup_sat_by_temp(T_C: float) -> dict[str, float]:
    """Interpolates saturated R-134a properties from Table A-11 at temperature T_C.

    Args:
        T_C: Saturation temperature in °C (between -40 and 100 °C).

    Returns:
        Dictionary of saturated properties (`P_sat_kPa`, `v_f`, `v_g`, `h_f`, `h_fg`,
        `h_g`, `s_f`, `s_fg`, `s_g`).
    """
    temps = [row[0] for row in TABLE_A11]
    keys = ("P_sat_kPa", "v_f", "v_g", "h_f", "h_fg", "h_g", "s_f", "s_fg", "s_g")
    return {
        key: linear_interpolate(T_C, temps, [row[i + 1] for row in TABLE_A11])
        for i, key in enumerate(keys)
    }


def lookup_sat_by_pressure(P_kPa: float) -> dict[str, float]:
    """Interpolates saturated R-134a properties from Table A-12 at pressure P_kPa.

    Args:
        P_kPa: Saturation pressure in kPa (between 60 and 3000 kPa).

    Returns:
        Dictionary of saturated properties (`T_sat_C`, `v_f`, `v_g`, `h_f`, `h_fg`,
        `h_g`, `s_f`, `s_fg`, `s_g`).
    """
    pressures = [row[0] for row in TABLE_A12]
    keys = ("T_sat_C", "v_f", "v_g", "h_f", "h_fg", "h_g", "s_f", "s_fg", "s_g")
    return {
        key: linear_interpolate(P_kPa, pressures, [row[i + 1] for row in TABLE_A12])
        for i, key in enumerate(keys)
    }


def _bracket_isobars(P_MPa: float) -> tuple[float, float]:
    """Finds bounding pressure isobars in Table A-13 for a given pressure."""
    pressures = sorted(TABLE_A13.keys())
    if P_MPa < pressures[0] or P_MPa > pressures[-1]:
        raise ValueError(
            f"Pressure P={P_MPa} MPa outside Table A-13 range [{pressures[0]}, {pressures[-1]}]."
        )
    for i in range(len(pressures) - 1):
        if pressures[i] <= P_MPa <= pressures[i + 1]:
            return pressures[i], pressures[i + 1]
    return pressures[-2], pressures[-1]


def lookup_superheated_by_pt(P_MPa: float, T_C: float) -> dict[str, float]:
    """Looks up or bilinearly interpolates superheated R-134a `(v, h, s)` at `(P_MPa, T_C)`.

    Args:
        P_MPa: Pressure in MPa (0.06 to 1.60 MPa).
        T_C: Temperature in °C (must be >= saturation temperature at P_MPa).

    Returns:
        Dictionary with `v_m3_kg`, `h_kJ_kg`, `s_kJ_kgK`, and `T_sat_C`.
    """
    sat = lookup_sat_by_pressure(P_MPa * 1000.0)
    if T_C < sat["T_sat_C"] - 1e-6:
        raise ValueError(
            f"State (P={P_MPa} MPa, T={T_C} °C) is below saturation T_sat={sat['T_sat_C']:.2f} °C."
        )

    def _interp_isobar(p_iso: float) -> tuple[float, float, float]:
        """Interpolate `(v, h, s)` along a single tabulated isobar at target `T_C`."""
        rows = TABLE_A13[p_iso]
        t_vals = [r[0] for r in rows]
        t_query = max(T_C, t_vals[0])
        v = linear_interpolate(t_query, t_vals, [r[1] for r in rows])
        h = linear_interpolate(t_query, t_vals, [r[2] for r in rows])
        s = linear_interpolate(t_query, t_vals, [r[3] for r in rows])
        return v, h, s

    if P_MPa in TABLE_A13:
        v, h, s = _interp_isobar(P_MPa)
    else:
        p0, p1 = _bracket_isobars(P_MPa)
        v0, h0, s0 = _interp_isobar(p0)
        v1, h1, s1 = _interp_isobar(p1)
        frac = (P_MPa - p0) / (p1 - p0)
        v = v0 + frac * (v1 - v0)
        h = h0 + frac * (h1 - h0)
        s = s0 + frac * (s1 - s0)

    return {"v_m3_kg": v, "h_kJ_kg": h, "s_kJ_kgK": s, "T_sat_C": sat["T_sat_C"]}


def lookup_superheated_by_ps(P_MPa: float, s_kJ_kgK: float) -> dict[str, float]:
    """Interpolates superheated R-134a `(T, v, h)` at `(P_MPa, s_kJ_kgK)` from Table A-13.

    Args:
        P_MPa: Pressure in MPa (0.06 to 1.60 MPa).
        s_kJ_kgK: Specific entropy in kJ/(kg·K).

    Returns:
        Dictionary with `T_C`, `v_m3_kg`, `h_kJ_kg`, and `T_sat_C`.
    """
    sat = lookup_sat_by_pressure(P_MPa * 1000.0)

    def _interp_isobar_s(p_iso: float) -> tuple[float, float, float]:
        """Interpolate `(T, v, h)` along a single tabulated isobar at target `s_kJ_kgK`."""
        rows = TABLE_A13[p_iso]
        s_vals = [r[3] for r in rows]
        t_res = linear_interpolate(s_kJ_kgK, s_vals, [r[0] for r in rows])
        v_res = linear_interpolate(s_kJ_kgK, s_vals, [r[1] for r in rows])
        h_res = linear_interpolate(s_kJ_kgK, s_vals, [r[2] for r in rows])
        return t_res, v_res, h_res

    if P_MPa in TABLE_A13:
        t_val, v_val, h_val = _interp_isobar_s(P_MPa)
    else:
        p0, p1 = _bracket_isobars(P_MPa)
        t0, v0, h0 = _interp_isobar_s(p0)
        t1, v1, h1 = _interp_isobar_s(p1)
        frac = (P_MPa - p0) / (p1 - p0)
        t_val = t0 + frac * (t1 - t0)
        v_val = v0 + frac * (v1 - v0)
        h_val = h0 + frac * (h1 - h0)

    return {"T_C": t_val, "v_m3_kg": v_val, "h_kJ_kg": h_val, "T_sat_C": sat["T_sat_C"]}


# ---------------------------------------------------------------------------
# 0D Cycle Solver
# ---------------------------------------------------------------------------


@pa.check_types
def solve_cycle_states(config: CycleInputConfig) -> DataFrame[ThermodynamicStatesSchema]:
    """Determines all five thermodynamic states (1, 2s, 2, 3, 4) from R-134a tables.

    Args:
        config: Validated CycleInputConfig specifying pressures, temperatures, and mass flow.

    Returns:
        Pandera-validated DataFrame containing States 1, 2s, 2, 3, and 4.
    """
    logger.info(
        "Solving 0D R-134a cycle states: P1=%.3f MPa, T1=%.2f °C, P2=%.3f MPa, T2=%.2f °C",
        config.P1_MPa,
        config.T1_C,
        config.P2_MPa,
        config.T2_C,
    )

    # State 1: Compressor inlet (superheated vapor)
    s1_props = lookup_superheated_by_pt(config.P1_MPa, config.T1_C)
    delta_t_sup_1 = config.T1_C - s1_props["T_sat_C"]

    # State 2: Compressor actual exit (superheated vapor)
    s2_props = lookup_superheated_by_pt(config.P2_MPa, config.T2_C)
    delta_t_sup_2 = config.T2_C - s2_props["T_sat_C"]

    # State 2s: Isentropic compressor reference (P2, s2s = s1)
    s2s_props = lookup_superheated_by_ps(config.P2_MPa, s1_props["s_kJ_kgK"])
    delta_t_sup_2s = s2s_props["T_C"] - s2s_props["T_sat_C"]

    # State 3: Condenser outlet (subcooled liquid, incompressible approximation h3 ≈ h_f@T3)
    sat_p3 = lookup_sat_by_pressure(config.P3_MPa * 1000.0)
    sat_t3 = lookup_sat_by_temp(config.T3_C)
    if config.T3_C >= sat_p3["T_sat_C"]:
        raise ValueError(
            f"State 3 (T3={config.T3_C} °C) is not subcooled at P3={config.P3_MPa} MPa "
            f"(T_sat={sat_p3['T_sat_C']:.2f} °C)."
        )
    delta_t_sub_3 = sat_p3["T_sat_C"] - config.T3_C
    h3 = sat_t3["h_f"]
    s3 = sat_t3["s_f"]

    # State 4: Expansion valve outlet (isenthalpic throttling h4 = h3, two-phase at P4)
    sat_p4 = lookup_sat_by_pressure(config.P4_MPa * 1000.0)
    h4 = h3
    x4 = (h4 - sat_p4["h_f"]) / sat_p4["h_fg"]
    if not (0.0 <= x4 <= 1.0):
        raise ValueError(f"State 4 quality x4={x4:.4f} is outside two-phase region [0, 1].")
    s4 = sat_p4["s_f"] + x4 * sat_p4["s_fg"]

    records = [
        {
            "state_id": "1",
            "P_MPa": config.P1_MPa,
            "T_C": config.T1_C,
            "T_sat_C": s1_props["T_sat_C"],
            "h_kJ_kg": s1_props["h_kJ_kg"],
            "s_kJ_kgK": s1_props["s_kJ_kgK"],
            "phase": "superheated_vapor",
            "quality": np.nan,
            "DeltaT_sup_C": delta_t_sup_1,
            "DeltaT_sub_C": 0.0,
        },
        {
            "state_id": "2s",
            "P_MPa": config.P2_MPa,
            "T_C": s2s_props["T_C"],
            "T_sat_C": s2s_props["T_sat_C"],
            "h_kJ_kg": s2s_props["h_kJ_kg"],
            "s_kJ_kgK": s1_props["s_kJ_kgK"],
            "phase": "superheated_vapor",
            "quality": np.nan,
            "DeltaT_sup_C": delta_t_sup_2s,
            "DeltaT_sub_C": 0.0,
        },
        {
            "state_id": "2",
            "P_MPa": config.P2_MPa,
            "T_C": config.T2_C,
            "T_sat_C": s2_props["T_sat_C"],
            "h_kJ_kg": s2_props["h_kJ_kg"],
            "s_kJ_kgK": s2_props["s_kJ_kgK"],
            "phase": "superheated_vapor",
            "quality": np.nan,
            "DeltaT_sup_C": delta_t_sup_2,
            "DeltaT_sub_C": 0.0,
        },
        {
            "state_id": "3",
            "P_MPa": config.P3_MPa,
            "T_C": config.T3_C,
            "T_sat_C": sat_p3["T_sat_C"],
            "h_kJ_kg": h3,
            "s_kJ_kgK": s3,
            "phase": "subcooled_liquid",
            "quality": np.nan,
            "DeltaT_sup_C": 0.0,
            "DeltaT_sub_C": delta_t_sub_3,
        },
        {
            "state_id": "4",
            "P_MPa": config.P4_MPa,
            "T_C": sat_p4["T_sat_C"],
            "T_sat_C": sat_p4["T_sat_C"],
            "h_kJ_kg": h4,
            "s_kJ_kgK": s4,
            "phase": "two_phase",
            "quality": x4,
            "DeltaT_sup_C": 0.0,
            "DeltaT_sub_C": 0.0,
        },
    ]
    return pd.DataFrame(records)


@pa.check_types
def compute_cycle_performance(
    states_df: DataFrame[ThermodynamicStatesSchema],
    mass_flow_kg_s: float,
) -> PerformanceMetrics:
    """Computes full-precision cycle thermal rates, isentropic efficiency, and COPs.

    Args:
        states_df: Validated thermodynamic states DataFrame (1, 2s, 2, 3, 4).
        mass_flow_kg_s: Refrigerant mass flow rate in kg/s.

    Returns:
        PerformanceMetrics model with full-precision quantities and conservation checks.

    Raises:
        ValueError: If mass_flow_kg_s <= 0 or enthalpy differences violate energy flow signs.
    """
    if mass_flow_kg_s <= 0.0:
        raise ValueError(f"mass_flow_kg_s must be positive, got {mass_flow_kg_s}.")

    by_id = states_df.set_index("state_id")
    h1 = float(by_id.loc["1", "h_kJ_kg"])
    h2s = float(by_id.loc["2s", "h_kJ_kg"])
    h2 = float(by_id.loc["2", "h_kJ_kg"])
    h3 = float(by_id.loc["3", "h_kJ_kg"])
    h4 = float(by_id.loc["4", "h_kJ_kg"])

    q_dot_l = mass_flow_kg_s * (h1 - h4)
    w_dot_comp = mass_flow_kg_s * (h2 - h1)
    q_dot_h = mass_flow_kg_s * (h2 - h3)

    eta_c = (h2s - h1) / (h2 - h1)
    eta_c_textbook = (round(h2s, 2) - h1) / (h2 - h1)

    cop_r = q_dot_l / w_dot_comp
    cop_bc = q_dot_h / w_dot_comp

    first_law_res = (q_dot_l + w_dot_comp) - q_dot_h
    cop_id_res = cop_bc - (cop_r + 1.0)

    logger.info(
        "Cycle performance: Q_L=%.4f kW, W_comp=%.4f kW, Q_H=%.4f kW, COP_R=%.4f, COP_BC=%.4f",
        q_dot_l,
        w_dot_comp,
        q_dot_h,
        cop_r,
        cop_bc,
    )

    return PerformanceMetrics(
        Q_dot_L_kW=q_dot_l,
        W_dot_comp_kW=w_dot_comp,
        Q_dot_H_kW=q_dot_h,
        eta_C=eta_c,
        eta_C_textbook_h2s_rounded=eta_c_textbook,
        COP_R=cop_r,
        COP_BC=cop_bc,
        first_law_residual_kW=first_law_res,
        cop_identity_residual=cop_id_res,
    )


# ---------------------------------------------------------------------------
# 0D-to-2D Evaporator Coupling
# ---------------------------------------------------------------------------


def compute_evaporator_coupling(
    Q_dot_L_kW: float,
    config: EvaporatorCouplingConfig | None = None,
) -> CouplingOutput:
    """Computes the 0D-to-2D laminar air-side evaporator channel coupling parameters.

    Enforces strictly laminar regime (Re_Dh < 1500) and applies steady enthalpy conservation
    over N_channels parallel plates (one wall uniform heat flux q''_wall, opposite adiabatic).

    Args:
        Q_dot_L_kW: Evaporator cooling capacity in kW from the 0D cycle.
        config: Validated EvaporatorCouplingConfig (uses nominal bank geometry if None).

    Returns:
        CouplingOutput matching PROJECT.md § Interface Contracts.

    Raises:
        ValueError: If Q_dot_L_kW <= 0 or hydraulic Reynolds number Re_Dh >= 1500.
    """
    if Q_dot_L_kW <= 0.0:
        raise ValueError(f"Q_dot_L_kW must be positive, got {Q_dot_L_kW}.")
    cfg = config or EvaporatorCouplingConfig()

    d_h_m = 2.0 * cfg.H_m
    k_w_mk = cfg.mu_Pa_s * cfg.cp_J_kgK / cfg.Pr
    re_h = cfg.rho_kg_m3 * cfg.U_in_m_s * cfg.H_m / cfg.mu_Pa_s
    re_dh = cfg.rho_kg_m3 * cfg.U_in_m_s * d_h_m / cfg.mu_Pa_s

    if re_dh >= 1500.0:
        raise ValueError(
            f"Laminar regime requirement violated: Re_Dh={re_dh:.2f} >= 1500.0 "
            "(adjust H_m or U_in_m_s)."
        )

    m_dot_ch = cfg.rho_kg_m3 * cfg.U_in_m_s * cfg.H_m * cfg.W_m
    m_dot_total = cfg.N_channels * m_dot_ch

    q_dot_l_w = Q_dot_L_kW * 1000.0
    delta_t_air = q_dot_l_w / (m_dot_total * cfg.cp_J_kgK)
    t_out_k = cfg.T_in_K - delta_t_air
    if t_out_k <= 0.0:
        raise ValueError(f"Non-physical outlet temperature T_out_0D_K={t_out_k:.2f} K <= 0.")

    a_ch = cfg.W_m * cfg.L_m
    a_total = cfg.N_channels * a_ch
    q_ch_w = q_dot_l_w / cfg.N_channels
    q_wall_w_m2 = -q_dot_l_w / a_total

    # Hydrodynamic and thermal entrance lengths for parallel plates (Shah & London / Incropera)
    l_h_m = 0.011 * re_dh * d_h_m
    l_t_m = 0.04 * re_dh * cfg.Pr * d_h_m

    # Analytical fully developed wall temperature at outlet
    h_fd = cfg.Nu_fd * k_w_mk / d_h_m
    delta_t_wb = abs(q_wall_w_m2) / h_fd
    t_wall_min_k = t_out_k - delta_t_wb
    if t_wall_min_k <= 0.0:
        raise ValueError(
            f"Non-physical analytical wall temperature T_wall_min_K={t_wall_min_k:.2f} K <= 0."
        )
    delta_p_fd_pa = 12.0 * cfg.mu_Pa_s * cfg.L_m * cfg.U_in_m_s / (cfg.H_m**2)

    logger.info(
        "Evaporator 2D coupling: Re_Dh=%.2f, q''_wall=%.4f W/m², "
        "T_out_0D=%.2f °C, T_wall_min=%.2f °C",
        re_dh,
        q_wall_w_m2,
        t_out_k - 273.15,
        t_wall_min_k - 273.15,
    )

    return CouplingOutput(
        N_channels=cfg.N_channels,
        H_m=cfg.H_m,
        D_h_m=d_h_m,
        W_m=cfg.W_m,
        L_m=cfg.L_m,
        U_in_m_s=cfg.U_in_m_s,
        T_in_K=cfg.T_in_K,
        T_in_C=cfg.T_in_K - 273.15,
        rho_kg_m3=cfg.rho_kg_m3,
        cp_J_kgK=cfg.cp_J_kgK,
        mu_Pa_s=cfg.mu_Pa_s,
        Pr=cfg.Pr,
        k_W_mK=k_w_mk,
        Re_H=re_h,
        Re_Dh=re_dh,
        m_dot_channel_kg_s=m_dot_ch,
        m_dot_total_kg_s=m_dot_total,
        DeltaT_air_0D_K=delta_t_air,
        T_out_0D_K=t_out_k,
        T_out_0D_C=t_out_k - 273.15,
        A_channel_m2=a_ch,
        A_total_m2=a_total,
        Q_channel_W=q_ch_w,
        q_wall_W_m2=q_wall_w_m2,
        L_h_m=l_h_m,
        L_t_m=l_t_m,
        h_fd_W_m2K=h_fd,
        DeltaP_fd_Pa=delta_p_fd_pa,
        T_wall_min_analytical_K=t_wall_min_k,
        T_wall_min_analytical_C=t_wall_min_k - 273.15,
    )


# ---------------------------------------------------------------------------
# Parametric Carnot vs. Vapor-Compression Sweep
# ---------------------------------------------------------------------------


def compute_parametric_cop_sweep(
    T_L_values_C: list[float] | None = None,
    T_cond_C: float = 31.31,
    eta_C: float = 0.9385,
    DeltaT_sup_C: float = 8.77,
    DeltaT_sub_C: float = 1.64,
) -> list[dict[str, float]]:
    """Computes genuine parametric Carnot, Ideal VC, and Real VC COP curves over T_L.

    Evaluates thermodynamic properties at each evaporator saturation temperature T_L_C
    by interpolating R-134a Tables A-11, A-12, and A-13, demonstrating both COP degradation
    and suction density (volumetric capacity) collapse in cold-climate operation.

    Args:
        T_L_values_C: List of evaporator saturation temperatures in °C.
        T_cond_C: Condenser saturation temperature in °C (default 31.31 °C -> 0.80 MPa).
        eta_C: Compressor isentropic efficiency in (0, 1].
        DeltaT_sup_C: Suction superheat in K.
        DeltaT_sub_C: Condenser exit subcooling in K.

    Returns:
        List of dictionaries per T_L point with Carnot, Ideal VC, Real VC COPs and density.

    Raises:
        ValueError: If T_L >= T_cond or eta_C is not in (0, 1].
    """
    if not (0.0 < eta_C <= 1.0):
        raise ValueError(f"eta_C must be in (0, 1], got {eta_C}.")

    t_l_grid = (
        T_L_values_C
        if T_L_values_C is not None
        else [-25.0, -20.0, -18.77, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0]
    )

    sat_cond = lookup_sat_by_temp(T_cond_C)
    p_cond_mpa = sat_cond["P_sat_kPa"] / 1000.0
    sat_sub = lookup_sat_by_temp(T_cond_C - DeltaT_sub_C)
    h3 = sat_sub["h_f"]
    h4 = h3

    t_cond_k = T_cond_C + 273.15
    results: list[dict[str, float]] = []

    for t_l_c in t_l_grid:
        if t_l_c >= T_cond_C:
            raise ValueError(f"T_L ({t_l_c} °C) must be strictly below T_cond ({T_cond_C} °C).")
        t_l_k = t_l_c + 273.15

        cop_r_carnot = t_l_k / (t_cond_k - t_l_k)
        cop_bc_carnot = t_cond_k / (t_cond_k - t_l_k)

        sat_evap = lookup_sat_by_temp(t_l_c)
        p_evap_mpa = sat_evap["P_sat_kPa"] / 1000.0

        t_suction_c = t_l_c + DeltaT_sup_C
        if DeltaT_sup_C > 0.0:
            st1 = lookup_superheated_by_pt(p_evap_mpa, t_suction_c)
            h1 = st1["h_kJ_kg"]
            s1 = st1["s_kJ_kgK"]
            v1 = st1["v_m3_kg"]
        else:
            h1 = sat_evap["h_g"]
            s1 = sat_evap["s_g"]
            v1 = sat_evap["v_g"]

        st2s = lookup_superheated_by_ps(p_cond_mpa, s1)
        h2s = st2s["h_kJ_kg"]
        w_ideal = h2s - h1
        w_real = w_ideal / eta_C
        q_l_spec = h1 - h4
        q_h_ideal = h2s - h3
        q_h_real = (h1 + w_real) - h3

        cop_r_ideal = q_l_spec / w_ideal
        cop_bc_ideal = q_h_ideal / w_ideal
        cop_r_real = q_l_spec / w_real
        cop_bc_real = q_h_real / w_real
        rho_suction = 1.0 / v1

        results.append(
            {
                "T_evap_C": t_l_c,
                "P_evap_kPa": sat_evap["P_sat_kPa"],
                "rho_suction_kg_m3": rho_suction,
                "q_vol_kJ_m3": q_l_spec * rho_suction,
                "COP_R_carnot": cop_r_carnot,
                "COP_BC_carnot": cop_bc_carnot,
                "COP_R_ideal_vc": cop_r_ideal,
                "COP_BC_ideal_vc": cop_bc_ideal,
                "COP_R_real_vc": cop_r_real,
                "COP_BC_real_vc": cop_bc_real,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Full Pipeline & JSON Export
# ---------------------------------------------------------------------------


def build_saturation_dome_sample() -> list[dict[str, float]]:
    """Extracts R-134a saturation dome coordinates (T-s and P-h) from Table A-11."""
    return [
        {
            "T_C": row[0],
            "P_MPa": row[1] / 1000.0,
            "h_f_kJ_kg": row[4],
            "h_g_kJ_kg": row[6],
            "s_f_kJ_kgK": row[7],
            "s_g_kJ_kgK": row[9],
        }
        for row in TABLE_A11
    ]


def run_ex_11_2_analysis(output_path: Path | None = None) -> dict[str, Any]:
    """Executes the full 0D Exemplo 11-2 calculation, 2D coupling, and sweep export.

    Args:
        output_path: Optional JSON destination path.

    Returns:
        Complete JSON-serializable dictionary matching PROJECT.md § Interface Contracts.
    """
    cycle_cfg = CycleInputConfig()
    states_df = solve_cycle_states(cycle_cfg)
    perf = compute_cycle_performance(states_df, cycle_cfg.mass_flow_kg_s)
    coupling = compute_evaporator_coupling(perf.Q_dot_L_kW)
    sweep = compute_parametric_cop_sweep()
    dome = build_saturation_dome_sample()

    states_dict: dict[str, dict[str, Any]] = {}
    for row in states_df.to_dict(orient="records"):
        sid = str(row["state_id"])
        quality_val = None if pd.isna(row["quality"]) else float(row["quality"])
        states_dict[sid] = {
            "state_id": sid,
            "P_MPa": float(row["P_MPa"]),
            "P_kPa": float(row["P_MPa"]) * 1000.0,
            "T_C": float(row["T_C"]),
            "T_K": float(row["T_C"]) + 273.15,
            "T_sat_C": float(row["T_sat_C"]),
            "h_kJ_kg": float(row["h_kJ_kg"]),
            "s_kJ_kgK": float(row["s_kJ_kgK"]),
            "phase": str(row["phase"]),
            "quality": quality_val,
            "DeltaT_sup_C": float(row["DeltaT_sup_C"]),
            "DeltaT_sub_C": float(row["DeltaT_sub_C"]),
        }

    payload: dict[str, Any] = {
        "metadata": {
            "source": (
                "Çengel & Boles, Termodinâmica (7ª ed.), Exemplo 11-2 e "
                "Apêndice 1 (Tabelas A-11, A-12, A-13)"
            ),
            "refrigerant": cycle_cfg.refrigerant,
            "mass_flow_kg_s": cycle_cfg.mass_flow_kg_s,
            "tons_of_refrigeration": perf.Q_dot_L_kW / 3.517,
        },
        "states": states_dict,
        "performance": perf.model_dump(),
        "coupling_2d": coupling.model_dump(),
        "parametric_sweep_T_L": sweep,
        "saturation_dome": dome,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        logger.info("Exported 0D cycle contract JSON to %s", output_path)

    return payload


def main() -> None:
    """CLI entrypoint generating presentation/public/data/cycle_0d.json."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    repo_root = Path(__file__).resolve().parent.parent
    out_file = repo_root / "presentation" / "public" / "data" / "cycle_0d.json"
    run_ex_11_2_analysis(output_path=out_file)


if __name__ == "__main__":
    main()
