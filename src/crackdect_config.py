"""main.py 與 validate.py 共用的 CrackDect 參數，只改這裡。"""

CRACKDECT_PARAMETERS = {
    "theta": 90,
    "theta_offsets": (-7, 0, 7),
    "crack_width": 3,
    "ar": 3.0,
    "bandwidth": 1.2,
    "n_stds": 3,
    "min_size": 20,
    "threshold": "yen",
    "sensitivity": 10,
    "background_sigma": 6,
    # 固定門檻（本課程實作自行加入，非 CrackDect 原方法）。
    # 越接近 0 抓越多，例如 -1.2 比 -1.4 多；設為 None 則改回 yen + sensitivity。
    "fixed_threshold": -1.4,
}