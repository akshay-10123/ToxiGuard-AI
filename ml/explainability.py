"""Explainable AI via Captum Integrated Gradients with subword aggregation and faithfulness testing."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients

from ml.config import LABEL_ID_TO_API
from ml.preprocessing import preprocess_text

logger = logging.getLogger(__name__)


def _classify_importance(abs_score: float, max_abs: float) -> str:
    if max_abs <= 1e-9:
        return "Low"
    ratio = abs_score / max_abs
    if ratio >= 0.55:
        return "High"
    if ratio >= 0.25:
        return "Medium"
    return "Low"


def _merge_subwords(
    tokens: List[str],
    scores: List[float],
    special_tokens: set,
) -> List[Dict[str, Any]]:
    """Merge SentencePiece ('▁') or WordPiece ('##') subwords into readable word-level attributions."""
    words: List[Dict[str, Any]] = []
    current_pieces: List[str] = []
    current_score = 0.0

    def _flush() -> None:
        nonlocal current_pieces, current_score
        if not current_pieces:
            return
        word = "".join(current_pieces).strip()
        if word:
            words.append({"word": word, "score": float(current_score)})
        current_pieces = []
        current_score = 0.0

    for tok, sc in zip(tokens, scores):
        if tok in special_tokens:
            _flush()
            continue

        # SentencePiece prefix '▁' starts a new word
        if tok.startswith("▁"):
            _flush()
            clean_tok = tok.lstrip("▁")
            if clean_tok:
                current_pieces.append(clean_tok)
                current_score += sc
        elif tok.startswith("##"):
            current_pieces.append(tok[2:])
            current_score += sc
        else:
            # Continuation subword (in SentencePiece, tokens without leading '▁' continue previous word)
            if current_pieces:
                current_pieces.append(tok)
                current_score += sc
            else:
                current_pieces.append(tok)
                current_score += sc

    _flush()
    return words


class ToxicGuardExplainer:
    """Computes Captum LayerIntegratedGradients token attributions and perturbation validation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: Optional[torch.device] = None,
        max_length: int = 128,
        n_steps: int = 32,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cpu")
        self.max_length = max_length
        self.n_steps = n_steps

        self.model.to(self.device)
        self.model.eval()

        embedding_layer = self.model.get_input_embeddings()
        self.lig = LayerIntegratedGradients(self._forward_func, embedding_layer)

        self.special_tokens = set(getattr(self.tokenizer, "all_special_tokens", ["<s>", "</s>", "<pad>", "<unk>"]))
        self.pad_id = int(getattr(self.tokenizer, "pad_token_id", 1) or 0)
        self.mask_token = getattr(self.tokenizer, "mask_token", None) or "[MASK]"

    def _forward_func(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        return F.softmax(logits, dim=-1)

    def _predict_probs(self, text: str) -> Tuple[int, float, Dict[str, float]]:
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items() if torch.is_tensor(v)}
        with torch.no_grad():
            outputs = self.model(**encoded)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            probs = F.softmax(logits, dim=-1).squeeze(0).detach().cpu().tolist()
        non_toxic_p = float(probs[0])
        toxic_p = float(probs[1])
        pred_id = 1 if toxic_p >= non_toxic_p else 0
        return pred_id, (toxic_p if pred_id == 1 else non_toxic_p), {
            "toxic": round(toxic_p, 4),
            "non_toxic": round(non_toxic_p, 4),
        }

    def _validate_with_perturbation(
        self,
        cleaned_text: str,
        word_attributions: List[Dict[str, Any]],
        target_id: int,
        original_target_prob: float,
    ) -> Dict[str, Any]:
        """Validate attributions by deleting/masking top positive-contributing words and re-predicting."""
        positive_words = [
            w["word"] for w in word_attributions if w["score"] > 0 and len(w["word"].strip()) > 0
        ]
        top_words = positive_words[: min(3, len(positive_words))]
        if not top_words:
            return {
                "tested_words": [],
                "original_target_prob": round(original_target_prob, 4),
                "perturbed_target_prob": round(original_target_prob, 4),
                "confidence_drop": 0.0,
                "prediction_flipped": False,
                "faithfulness_verified": False,
            }

        perturbed_text = cleaned_text
        for word in top_words:
            perturbed_text = perturbed_text.replace(word, " ", 1)
        perturbed_text = " ".join(perturbed_text.split())
        if not perturbed_text:
            perturbed_text = self.mask_token

        new_pred_id, _, new_probs = self._predict_probs(perturbed_text)
        target_key = LABEL_ID_TO_API[target_id]
        perturbed_prob = float(new_probs[target_key])
        drop = original_target_prob - perturbed_prob

        return {
            "tested_words": top_words,
            "perturbed_text": perturbed_text,
            "original_target_prob": round(original_target_prob, 4),
            "perturbed_target_prob": round(perturbed_prob, 4),
            "confidence_drop": round(drop, 4),
            "prediction_flipped": new_pred_id != target_id,
            "faithfulness_verified": drop > 0.01 or (new_pred_id != target_id),
        }

    def explain(self, text: str, language: str = "auto", target_class: Optional[int] = None) -> Dict[str, Any]:
        """Compute Captum Integrated Gradients word attributions and validate explanation faithfulness."""
        prep = preprocess_text(text, language=language)

        encoded = self.tokenizer(
            prep.cleaned_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        pred_id, confidence, probabilities = self._predict_probs(prep.cleaned_text)
        target_id = pred_id if target_class is None else int(target_class)

        # Preserve boundary special tokens (<s>, </s>) in baseline, pad interior content tokens
        baseline_ids = input_ids.clone()
        if baseline_ids.size(1) > 2:
            baseline_ids[:, 1:-1] = self.pad_id
        else:
            baseline_ids[:, :] = self.pad_id

        attributions, delta = self.lig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=(attention_mask,),
            target=target_id,
            n_steps=self.n_steps,
            return_convergence_delta=True,
        )

        # Sum attribution across embedding dimensions
        token_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu().tolist()
        token_ids = input_ids.squeeze(0).detach().cpu().tolist()
        raw_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)

        # Filter non-special token scores for subword-level breakdown
        token_details: List[Dict[str, Any]] = []
        for tok, sc in zip(raw_tokens, token_scores):
            if tok in self.special_tokens:
                continue
            token_details.append({"token": tok, "score": round(float(sc), 5)})

        merged_words = _merge_subwords(raw_tokens, token_scores, self.special_tokens)

        max_abs = max((abs(w["score"]) for w in merged_words), default=0.0)
        sorted_words = sorted(merged_words, key=lambda x: abs(x["score"]), reverse=True)

        ranked_words: List[Dict[str, Any]] = []
        for item in sorted_words:
            sc = float(item["score"])
            norm_sc = (sc / max_abs) if max_abs > 1e-9 else 0.0
            ranked_words.append(
                {
                    "word": item["word"],
                    "score": round(sc, 5),
                    "normalized_score": round(norm_sc, 4),
                    "abs_score": round(abs(sc), 5),
                    "importance": _classify_importance(abs(sc), max_abs),
                    "direction": LABEL_ID_TO_API[target_id] if sc >= 0 else ("non_toxic" if target_id == 1 else "toxic"),
                }
            )

        # Highlight list in original word order for UI inline rendering
        highlights: List[Dict[str, Any]] = []
        for item in merged_words:
            sc = float(item["score"])
            norm_sc = (sc / max_abs) if max_abs > 1e-9 else 0.0
            highlights.append(
                {
                    "word": item["word"],
                    "score": round(sc, 5),
                    "normalized_score": round(norm_sc, 4),
                    "importance": _classify_importance(abs(sc), max_abs),
                    "supports_prediction": sc >= 0,
                }
            )

        target_key = LABEL_ID_TO_API[target_id]
        validation = self._validate_with_perturbation(
            cleaned_text=prep.cleaned_text,
            word_attributions=sorted_words,
            target_id=target_id,
            original_target_prob=probabilities[target_key],
        )

        return {
            "prediction": LABEL_ID_TO_API[pred_id],
            "target_explained": target_key,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "language": prep.language,
            "script": prep.script,
            "preprocessed_text": prep.cleaned_text,
            "method": "Captum LayerIntegratedGradients",
            "convergence_delta": round(float(delta.abs().mean().item()), 6),
            "highlights": highlights,
            "word_attributions": ranked_words,
            "subword_attributions": token_details,
            "validation": validation,
        }
