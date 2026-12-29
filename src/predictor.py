import numpy as np
import torch

from app.predictor import TicketPredictor
from src.model import collate


class Predictor:

    def __init__(self):
        self.ticket_predictor = TicketPredictor()
        self.labels = self.ticket_predictor.labels

    def predict_proba(self, texts):
        token_ids = [
            self.ticket_predictor.featurizer.transform_one(text)
            for text in texts
        ]

        input_ids, offsets = collate(token_ids)

        with torch.inference_mode():
            logits = self.ticket_predictor.model(input_ids, offsets)
            probabilities = torch.softmax(logits, dim=1)

        return probabilities.cpu().numpy()
