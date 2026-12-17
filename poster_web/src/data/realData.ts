// Generado automáticamente a partir de results/ (make_poster_data.py). No editar a mano.
import type { BoxStat, CoherenceGroup, BiomarkerGradePanel, ImportanceItem } from './posterData';

export const VESSEL_DICE_BOXES: { frangi: BoxStat[]; unet: BoxStat[] } = {
  "frangi": [
    {
      "group": "DMAE",
      "min": 0.2142,
      "q1": 0.4409,
      "median": 0.5449,
      "q3": 0.6223,
      "max": 0.7761
    },
    {
      "group": "Sano",
      "min": 0.3191,
      "q1": 0.4352,
      "median": 0.4844,
      "q3": 0.5263,
      "max": 0.6284
    },
    {
      "group": "RD",
      "min": 0.0633,
      "q1": 0.3017,
      "median": 0.4097,
      "q3": 0.497,
      "max": 0.7063
    },
    {
      "group": "Glaucoma",
      "min": 0.0088,
      "q1": 0.1638,
      "median": 0.3984,
      "q3": 0.5074,
      "max": 0.6446
    }
  ],
  "unet": [
    {
      "group": "DMAE",
      "min": 0.8817,
      "q1": 0.9172,
      "median": 0.935,
      "q3": 0.9453,
      "max": 0.9563
    },
    {
      "group": "Sano",
      "min": 0.8468,
      "q1": 0.8836,
      "median": 0.9099,
      "q3": 0.9292,
      "max": 0.9479
    },
    {
      "group": "RD",
      "min": 0.7919,
      "q1": 0.8778,
      "median": 0.9203,
      "q3": 0.9374,
      "max": 0.9558
    },
    {
      "group": "Glaucoma",
      "min": 0.7588,
      "q1": 0.8537,
      "median": 0.9101,
      "q3": 0.9379,
      "max": 0.9553
    }
  ]
};

export const VESSEL_CLDICE_BOXES: { frangi: BoxStat[]; unet: BoxStat[] } = {
  "frangi": [
    {
      "group": "DMAE",
      "min": 0.2066,
      "q1": 0.4128,
      "median": 0.4866,
      "q3": 0.5817,
      "max": 0.7246
    },
    {
      "group": "Sano",
      "min": 0.2865,
      "q1": 0.3936,
      "median": 0.439,
      "q3": 0.5041,
      "max": 0.6196
    },
    {
      "group": "RD",
      "min": 0.0668,
      "q1": 0.2797,
      "median": 0.3523,
      "q3": 0.4412,
      "max": 0.6781
    },
    {
      "group": "Glaucoma",
      "min": 0.0102,
      "q1": 0.166,
      "median": 0.3793,
      "q3": 0.4598,
      "max": 0.5875
    }
  ],
  "unet": [
    {
      "group": "DMAE",
      "min": 0.8373,
      "q1": 0.9101,
      "median": 0.9457,
      "q3": 0.9601,
      "max": 0.9743
    },
    {
      "group": "Sano",
      "min": 0.8569,
      "q1": 0.9089,
      "median": 0.9297,
      "q3": 0.9466,
      "max": 0.9674
    },
    {
      "group": "RD",
      "min": 0.8276,
      "q1": 0.8869,
      "median": 0.9235,
      "q3": 0.9421,
      "max": 0.9659
    },
    {
      "group": "Glaucoma",
      "min": 0.7165,
      "q1": 0.8369,
      "median": 0.9205,
      "q3": 0.9423,
      "max": 0.9709
    }
  ]
};

export const AV_COHERENCE_DATA: CoherenceGroup[] = [
  {
    "group": "DMAE",
    "pixel": {
      "mean": 14.15,
      "sd": 4.5
    },
    "segmentVote": {
      "mean": 4.12,
      "sd": 0.71
    },
    "neighbors": {
      "mean": 3.79,
      "sd": 0.57
    }
  },
  {
    "group": "RD",
    "pixel": {
      "mean": 13.11,
      "sd": 4.19
    },
    "segmentVote": {
      "mean": 3.53,
      "sd": 1.14
    },
    "neighbors": {
      "mean": 3.14,
      "sd": 0.83
    }
  },
  {
    "group": "Glaucoma",
    "pixel": {
      "mean": 12.32,
      "sd": 5.75
    },
    "segmentVote": {
      "mean": 3.36,
      "sd": 0.91
    },
    "neighbors": {
      "mean": 3.1,
      "sd": 0.78
    }
  },
  {
    "group": "Sano",
    "pixel": {
      "mean": 13.18,
      "sd": 4.48
    },
    "segmentVote": {
      "mean": 3.78,
      "sd": 0.92
    },
    "neighbors": {
      "mean": 3.41,
      "sd": 1.0
    }
  }
];

export const DISC_DICE_BOXES: { clasico: BoxStat[]; unet: BoxStat[] } = {
  "clasico": [
    {
      "group": "G1020",
      "min": 0.6262,
      "q1": 0.7878,
      "median": 0.8618,
      "q3": 0.9009,
      "max": 0.9824
    },
    {
      "group": "REFUGE",
      "min": 0.6929,
      "q1": 0.8098,
      "median": 0.8489,
      "q3": 0.892,
      "max": 0.965
    },
    {
      "group": "ORIGA",
      "min": 0.7601,
      "q1": 0.8582,
      "median": 0.9019,
      "q3": 0.9261,
      "max": 0.9727
    },
    {
      "group": "PAPILA",
      "min": 0.5728,
      "q1": 0.6526,
      "median": 0.7008,
      "q3": 0.7721,
      "max": 0.9227
    },
    {
      "group": "Drishti",
      "min": 0.5883,
      "q1": 0.7217,
      "median": 0.7864,
      "q3": 0.8197,
      "max": 0.8788
    },
    {
      "group": "CRFO-v4",
      "min": 0.87,
      "q1": 0.8883,
      "median": 0.8919,
      "q3": 0.9114,
      "max": 0.9265
    }
  ],
  "unet": [
    {
      "group": "G1020",
      "min": 0.8631,
      "q1": 0.9239,
      "median": 0.9482,
      "q3": 0.9649,
      "max": 0.9826
    },
    {
      "group": "REFUGE",
      "min": 0.9056,
      "q1": 0.944,
      "median": 0.96,
      "q3": 0.9705,
      "max": 0.9899
    },
    {
      "group": "ORIGA",
      "min": 0.8864,
      "q1": 0.9322,
      "median": 0.9567,
      "q3": 0.9663,
      "max": 0.9837
    },
    {
      "group": "PAPILA",
      "min": 0.9027,
      "q1": 0.9419,
      "median": 0.9593,
      "q3": 0.9703,
      "max": 0.9887
    },
    {
      "group": "Drishti",
      "min": 0.9604,
      "q1": 0.9703,
      "median": 0.976,
      "q3": 0.9816,
      "max": 0.9915
    },
    {
      "group": "CRFO-v4",
      "min": 0.9514,
      "q1": 0.9527,
      "median": 0.9545,
      "q3": 0.9642,
      "max": 0.9798
    }
  ]
};

export const DISC_ERROR_BOXES: { clasico: BoxStat[]; unet: BoxStat[] } = {
  "clasico": [
    {
      "group": "G1020",
      "min": 0.013,
      "q1": 0.0998,
      "median": 0.183,
      "q3": 0.3152,
      "max": 0.5571
    },
    {
      "group": "REFUGE",
      "min": 0.0063,
      "q1": 0.1309,
      "median": 0.202,
      "q3": 0.275,
      "max": 0.4431
    },
    {
      "group": "ORIGA",
      "min": 0.0115,
      "q1": 0.0663,
      "median": 0.1002,
      "q3": 0.1391,
      "max": 0.2401
    },
    {
      "group": "PAPILA",
      "min": 0.0058,
      "q1": 0.0945,
      "median": 0.1483,
      "q3": 0.2195,
      "max": 0.4019
    },
    {
      "group": "Drishti",
      "min": 0.0108,
      "q1": 0.0784,
      "median": 0.1231,
      "q3": 0.1303,
      "max": 0.1789
    },
    {
      "group": "CRFO-v4",
      "min": 0.1113,
      "q1": 0.114,
      "median": 0.1214,
      "q3": 0.1664,
      "max": 0.184
    }
  ],
  "unet": [
    {
      "group": "G1020",
      "min": 0.0061,
      "q1": 0.0288,
      "median": 0.0466,
      "q3": 0.0785,
      "max": 0.1454
    },
    {
      "group": "REFUGE",
      "min": 0.0052,
      "q1": 0.0241,
      "median": 0.0375,
      "q3": 0.0571,
      "max": 0.0983
    },
    {
      "group": "ORIGA",
      "min": 0.0028,
      "q1": 0.0197,
      "median": 0.031,
      "q3": 0.0468,
      "max": 0.0819
    },
    {
      "group": "PAPILA",
      "min": 0.0024,
      "q1": 0.0201,
      "median": 0.0402,
      "q3": 0.057,
      "max": 0.0881
    },
    {
      "group": "Drishti",
      "min": 0.0044,
      "q1": 0.0196,
      "median": 0.0247,
      "q3": 0.031,
      "max": 0.0452
    },
    {
      "group": "CRFO-v4",
      "min": 0.0177,
      "q1": 0.0237,
      "median": 0.0257,
      "q3": 0.0348,
      "max": 0.0431
    }
  ]
};

export const BIOMARKER_PANELS: BiomarkerGradePanel[] = [
  {
    "id": "fractal",
    "label": "Dim. fractal",
    "statText": "ε² 0,24 · p < 0,001",
    "yMin": 1.0343,
    "yMax": 1.4728,
    "yTicks": [
      1.1001,
      1.2536,
      1.407
    ],
    "significant": true,
    "grades": [
      {
        "grade": "0",
        "q1": 1.3353,
        "median": 1.3593,
        "q3": 1.382,
        "min": 1.2703,
        "max": 1.4456
      },
      {
        "grade": "1",
        "q1": 1.3386,
        "median": 1.3616,
        "q3": 1.3829,
        "min": 1.2735,
        "max": 1.4392
      },
      {
        "grade": "2",
        "q1": 1.3204,
        "median": 1.3563,
        "q3": 1.378,
        "min": 1.234,
        "max": 1.4493
      },
      {
        "grade": "3",
        "q1": 1.3059,
        "median": 1.3459,
        "q3": 1.3685,
        "min": 1.221,
        "max": 1.4294
      },
      {
        "grade": "4",
        "q1": 1.2115,
        "median": 1.2701,
        "q3": 1.3211,
        "min": 1.0578,
        "max": 1.4274
      }
    ]
  },
  {
    "id": "densidad",
    "label": "Densidad",
    "statText": "ε² 0,21 · p < 0,001",
    "yMin": -0.0099,
    "yMax": 0.1768,
    "yTicks": [
      0.0181,
      0.0835,
      0.1488
    ],
    "significant": true,
    "grades": [
      {
        "grade": "0",
        "q1": 0.1078,
        "median": 0.1176,
        "q3": 0.1265,
        "min": 0.0829,
        "max": 0.1539
      },
      {
        "grade": "1",
        "q1": 0.1102,
        "median": 0.1206,
        "q3": 0.1312,
        "min": 0.0834,
        "max": 0.16
      },
      {
        "grade": "2",
        "q1": 0.1059,
        "median": 0.1162,
        "q3": 0.1299,
        "min": 0.0708,
        "max": 0.1492
      },
      {
        "grade": "3",
        "q1": 0.1,
        "median": 0.1158,
        "q3": 0.1272,
        "min": 0.0592,
        "max": 0.1557
      },
      {
        "grade": "4",
        "q1": 0.0537,
        "median": 0.0779,
        "q3": 0.1049,
        "min": 0.0001,
        "max": 0.1668
      }
    ]
  },
  {
    "id": "segmentos",
    "label": "N.º segmentos",
    "statText": "ε² 0,21 · p < 0,001",
    "yMin": -17.5,
    "yMax": 346.5,
    "yTicks": [
      37.1,
      164.5,
      291.9
    ],
    "significant": true,
    "grades": [
      {
        "grade": "0",
        "q1": 172.0,
        "median": 202.0,
        "q3": 232.25,
        "min": 90.0,
        "max": 306.0
      },
      {
        "grade": "1",
        "q1": 178.0,
        "median": 207.5,
        "q3": 238.0,
        "min": 104.0,
        "max": 318.0
      },
      {
        "grade": "2",
        "q1": 157.0,
        "median": 200.0,
        "q3": 230.25,
        "min": 49.0,
        "max": 317.0
      },
      {
        "grade": "3",
        "q1": 149.0,
        "median": 187.0,
        "q3": 221.0,
        "min": 49.0,
        "max": 327.0
      },
      {
        "grade": "4",
        "q1": 80.75,
        "median": 122.0,
        "q3": 164.5,
        "min": 2.0,
        "max": 284.0
      }
    ]
  },
  {
    "id": "crve",
    "label": "CRVE (px)",
    "statText": "ε² 0,05 · p < 0,001",
    "yMin": 0.9368,
    "yMax": 36.2474,
    "yTicks": [
      6.2334,
      18.5921,
      30.9508
    ],
    "significant": true,
    "grades": [
      {
        "grade": "0",
        "q1": 17.2391,
        "median": 20.0341,
        "q3": 22.9107,
        "min": 8.9515,
        "max": 30.6775
      },
      {
        "grade": "1",
        "q1": 17.3576,
        "median": 20.2625,
        "q3": 22.8999,
        "min": 9.5097,
        "max": 29.6853
      },
      {
        "grade": "2",
        "q1": 17.1889,
        "median": 19.9191,
        "q3": 24.3411,
        "min": 7.3927,
        "max": 32.1068
      },
      {
        "grade": "3",
        "q1": 17.2465,
        "median": 20.4304,
        "q3": 23.5845,
        "min": 9.2988,
        "max": 32.1656
      },
      {
        "grade": "4",
        "q1": 12.6091,
        "median": 16.7973,
        "q3": 21.6615,
        "min": 2.8284,
        "max": 34.3558
      }
    ]
  },
  {
    "id": "calibre",
    "label": "Calibre medio (px)",
    "statText": "ε² 0,03 · p < 0,001",
    "yMin": 3.7777,
    "yMax": 9.3212,
    "yTicks": [
      4.6092,
      6.5494,
      8.4897
    ],
    "significant": true,
    "grades": [
      {
        "grade": "0",
        "q1": 6.1925,
        "median": 6.5399,
        "q3": 7.0012,
        "min": 5.1007,
        "max": 8.1685
      },
      {
        "grade": "1",
        "q1": 6.2474,
        "median": 6.6076,
        "q3": 6.9645,
        "min": 5.2996,
        "max": 7.9585
      },
      {
        "grade": "2",
        "q1": 6.3085,
        "median": 6.7337,
        "q3": 7.2097,
        "min": 5.2946,
        "max": 8.4934
      },
      {
        "grade": "3",
        "q1": 6.4568,
        "median": 6.8813,
        "q3": 7.3959,
        "min": 5.0713,
        "max": 8.7765
      },
      {
        "grade": "4",
        "q1": 5.915,
        "median": 6.5842,
        "q3": 7.2022,
        "min": 4.0747,
        "max": 9.0242
      }
    ]
  },
  {
    "id": "avr",
    "label": "AVR",
    "statText": "ε² 0,00 · p = 0,33",
    "yMin": 0.0222,
    "yMax": 2.4542,
    "yTicks": [
      0.387,
      1.2382,
      2.0894
    ],
    "significant": false,
    "grades": [
      {
        "grade": "0",
        "q1": 0.7433,
        "median": 0.9287,
        "q3": 1.1339,
        "min": 0.3047,
        "max": 1.717
      },
      {
        "grade": "1",
        "q1": 0.7598,
        "median": 0.9105,
        "q3": 1.1199,
        "min": 0.3362,
        "max": 1.6367
      },
      {
        "grade": "2",
        "q1": 0.7342,
        "median": 0.9077,
        "q3": 1.1811,
        "min": 0.2716,
        "max": 1.8333
      },
      {
        "grade": "3",
        "q1": 0.7693,
        "median": 0.9796,
        "q3": 1.1845,
        "min": 0.1982,
        "max": 1.7664
      },
      {
        "grade": "4",
        "q1": 0.717,
        "median": 0.983,
        "q3": 1.3686,
        "min": 0.1525,
        "max": 2.3239
      }
    ]
  }
];

export const PERMUTATION_IMPORTANCE: ImportanceItem[] = [
  {
    "name": "Dim. fractal",
    "drop": 0.0786,
    "sd": 0.0093
  },
  {
    "name": "Calibre medio",
    "drop": 0.0148,
    "sd": 0.0082
  },
  {
    "name": "DM media",
    "drop": 0.0063,
    "sd": 0.0075
  },
  {
    "name": "CRVE",
    "drop": 0.0043,
    "sd": 0.0047
  },
  {
    "name": "AVR",
    "drop": 0.0029,
    "sd": 0.0034
  },
  {
    "name": "Densidad",
    "drop": 0.0027,
    "sd": 0.0051
  },
  {
    "name": "CRAE",
    "drop": 0.0024,
    "sd": 0.0071
  },
  {
    "name": "N.º segmentos",
    "drop": 0.0018,
    "sd": 0.0067
  },
  {
    "name": "DM ponderada",
    "drop": 0,
    "sd": 0.0035
  },
  {
    "name": "N.º venas (zona B)",
    "drop": 0,
    "sd": 0.0004
  },
  {
    "name": "Calibre mediano",
    "drop": 0,
    "sd": 0.0025
  },
  {
    "name": "N.º arterias (zona B)",
    "drop": 0,
    "sd": 0.0003
  },
  {
    "name": "DM mediana",
    "drop": 0,
    "sd": 0.0065
  },
  {
    "name": "SOAM",
    "drop": 0,
    "sd": 0.0046
  }
];

export const ICC_ROWS: { name: string; unet: number; unetLo: number; unetHi: number; frangi: number }[] = [
  {
    "name": "Densidad",
    "unet": 0.976,
    "unetLo": 0.967,
    "unetHi": 0.982,
    "frangi": 0.186
  },
  {
    "name": "Dim. fractal",
    "unet": 0.927,
    "unetLo": 0.908,
    "unetHi": 0.942,
    "frangi": 0.614
  },
  {
    "name": "N.º segmentos",
    "unet": 0.922,
    "unetLo": 0.898,
    "unetHi": 0.941,
    "frangi": 0.407
  },
  {
    "name": "Calibre medio",
    "unet": 0.655,
    "unetLo": 0.501,
    "unetHi": 0.784,
    "frangi": -0.009
  },
  {
    "name": "Calibre mediano",
    "unet": 0.589,
    "unetLo": 0.434,
    "unetHi": 0.711,
    "frangi": -0.01
  },
  {
    "name": "DM ponderada",
    "unet": 0.241,
    "unetLo": 0.098,
    "unetHi": 0.589,
    "frangi": 0.008
  },
  {
    "name": "DM media",
    "unet": 0.27,
    "unetLo": 0.059,
    "unetHi": 0.555,
    "frangi": 0.004
  },
  {
    "name": "SOAM",
    "unet": 0.251,
    "unetLo": -0.002,
    "unetHi": 0.507,
    "frangi": 0.003
  },
  {
    "name": "DM mediana",
    "unet": 0.002,
    "unetLo": -0.307,
    "unetHi": 0.615,
    "frangi": 0.003
  }
];

export const CLASSIFIER_AUC: { name: string; auc: number; lo: number; hi: number }[] = [
  {
    "name": "CNN (imagen)",
    "auc": 0.929,
    "lo": 0.916,
    "hi": 0.94
  },
  {
    "name": "Solo biomarcadores",
    "auc": 0.71,
    "lo": 0.684,
    "hi": 0.735
  },
  {
    "name": "CNN + biomarcadores",
    "auc": 0.93,
    "lo": 0.918,
    "hi": 0.943
  }
];
