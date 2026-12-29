import torch


def load_record(path, nt):
    record = torch.load(path, map_location="cpu", weights_only=True)
    data = record.get("observed", record.get("continuous"))
    starts = record.get("shot_starts", record.get("dithers"))
    if data is None or starts is None:
        raise ValueError(f"{path}: expected observed and shot_starts")
    if data.ndim != 2 or not data.numel() or starts.ndim != 1 or not starts.numel():
        raise ValueError("Expected a receiver-by-time matrix and a vector of shot starts")
    if starts.is_floating_point() or starts.min() < 0 or starts.max() + nt > data.size(1):
        raise ValueError("Shot starts must be integer sample indices within the record")
    return data.float(), starts.long()
