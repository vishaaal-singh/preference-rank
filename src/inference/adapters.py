"""Lazy classical and transformer adapters using frozen research utilities."""
import json
import numpy as np

from ..calibration import calibrate
from ..features import extract_documents, response_lengths, vectorize, text_matrix
from ..evaluate import predict_ordered
from .registry import require_hash, CONFIG_SHA256


class ClassicalAdapter:
    def __init__(self, root, spec, artifact, shared):
        import sklearn
        import joblib
        if sklearn.__version__!="1.8.0":
            raise RuntimeError("Classical artifacts require scikit-learn 1.8.0; see deployment setup")
        hashes=artifact["classical_artifacts"]
        directory=root/"models/baseline"
        filename=spec.artifact+"_classifier.joblib"
        self.model=joblib.load(require_hash(directory/filename,hashes[filename]))
        if list(self.model.classes_)!=[0,1,2]:
            raise ValueError("Unexpected classifier class order")
        for name in ("vectorizer","scaler") if spec.artifact=="m3" else ("vectorizer",):
            if name not in shared:
                file=name+".joblib"
                shared[name]=joblib.load(require_hash(directory/file,hashes[file]))
        self.shared=shared
        self.enhanced=spec.artifact=="m3"

    def predict(self, records):
        from ..train_baseline import text_and_numeric
        vectors=vectorize(self.shared["vectorizer"],[extract_documents(r) for r in records])
        matrix=(text_and_numeric(vectors,[response_lengths(r) for r in records],self.shared["scaler"])
                if self.enhanced else text_matrix(*vectors))
        logits=np.asarray(self.model.decision_function(matrix),dtype=np.float64)
        p=predict_ordered(self.model,matrix)
        if not np.allclose(calibrate(logits,1,"logits"),p,atol=1e-12):
            raise ValueError("Classifier logits disagree with frozen predict_proba")
        return logits,p,None


class TransformerAdapter:
    def __init__(self, root, spec, artifact, device):
        import torch
        from transformers import AutoModelForSequenceClassification
        from ..transformer_data import BalancedTokenizer, load_tokenizer
        from ..train_transformer import state_hash
        self.device=torch.device(device)
        directory=root/"models/deployment"/spec.artifact
        require_hash(directory/"model.safetensors",artifact["models"][spec.name]["checkpoint_sha256"])
        require_hash(directory/"config.json","e732a87083fc889ba3063d3cb642ca46fe7909d0f4562dc7b31e8ddf3b5a6d2e")
        config=json.loads((root/"config/calibration_v1.json").read_bytes())
        tokenizer_dir=root/"models/deberta-v3-small"
        manifest=json.loads((tokenizer_dir/"checkpoint_manifest.json").read_bytes())
        # Pinned tokenizer integrity is independent of the fine-tuned weights.
        for name,expected in {"spm.model":"c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd","tokenizer_config.json":"3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d","config.json":"b0bb1caf90a50aa67d1085130508dfbf8646ac5a11928305e280b07a36e100ae"}.items():
            if manifest["files"][name]!=expected:
                raise ValueError("Tokenizer manifest differs from pinned revision")
            require_hash(tokenizer_dir/name,expected)
        self.tokenizer=load_tokenizer(tokenizer_dir)
        self.pipeline=BalancedTokenizer(self.tokenizer)
        self.model=AutoModelForSequenceClassification.from_pretrained(
            directory,local_files_only=True,use_safetensors=True).to(self.device)
        if self.model.config.id2label!={0:"A wins",1:"B wins",2:"Tie"}:
            raise ValueError("Unexpected transformer class order")
        if state_hash(self.model)!=config["state_sha256"][spec.artifact]:
            raise ValueError("Loaded transformer state differs from frozen checkpoint")
        self.model.eval()

    def predict(self, records):
        from ..calibration_gpu import paired_logits
        encoded=[self.pipeline.encode(sample,512) for sample in self.pipeline.tokenize_batch(records)]
        z,p=paired_logits(self.model,list(enumerate(encoded)),self.tokenizer,self.device)
        original=encoded[0]
        metadata={"max_tokens":512,"full_tokens":original.full_length,"encoded_tokens":len(original.input_ids),
                  "original_content_tokens":list(original.original_counts),"retained_content_tokens":list(original.retained_counts),
                  "dropped_turns":original.dropped_turns,"truncated":original.full_length>512}
        return z,p,metadata


