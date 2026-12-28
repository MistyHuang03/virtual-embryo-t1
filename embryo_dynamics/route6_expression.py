"""Stage3 coupled CP10K readout on an input-verified, ordered early split."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from encoder_decoder_v1 import EncoderDecoder
from .diagnostics_early import load_early
from .expression_transport import transfer_with_fixed_decoder
from .metrics.t1 import T1Scorer, _variogram
from .route6_protocol import CODE, ROOT, STAGE0, STAGES, read, save, verify
from .stage2 import _csr_holdout, _scores, _streams
from .stage3_expression import check_expression


def array_sha(a):
    return sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def csr_hashes(x):
    return dict(shape=list(x.shape), dtype=str(x.dtype), **{k:array_sha(getattr(x,k)) for k in
                ('data','indices','indptr')})


class ExpressionSplit(ExitStack):
    def __init__(self, split, stages, rows, registration):
        super().__init__()
        self.decoder = EncoderDecoder.load()
        folder = ROOT/split
        release_path = CODE/'data/latents/manifest.json'
        verify(release_path, registration['inputs'][str(release_path.relative_to(CODE))])
        release = read(release_path)
        matrices, provenance = [], {}
        with ExitStack() as opened:
            for i,(name,stage,r) in enumerate(zip(STAGES,stages,rows)):
                obs,s,info = load_early(CODE/'data',name,i,self.decoder,release,opened)
                for key in ('expression','latents'):
                    path = str(Path(info[key]).relative_to(CODE))
                    if info[key+'_sha256'] != registration['inputs'][path]:
                        raise ValueError(f'Raw data or latent fingerprint changed: {name}')
                expected = s.split=='validation' if split=='validation' else s.split!='train'
                np.testing.assert_array_equal(r, np.flatnonzero(expected))
                for field in ('z','types','barcodes','split'):
                    np.testing.assert_array_equal(getattr(s,field)[r], getattr(stage,field)[r])
                if stage.model_id != self.decoder.model_id or registration['decoder_id'] != stage.model_id:
                    raise ValueError('Wrong frozen decoder')
                matrix = _csr_holdout(obs,r)
                matrices.append(matrix)
                provenance[name] = dict(**info, rows_sha256=array_sha(r), barcodes_sha256=array_sha(s.barcodes[r]),
                                        csr=csr_hashes(matrix))
        self.x, y = matrices
        self.truth = y.toarray(order='C')
        self.rate = float(y.count_nonzero()/np.prod(y.shape))
        self.scorer = T1Scorer(self.truth,self.x.toarray(order='C'),seed=0)
        self.copy = _scores(self.scorer,self.x)
        if split=='stage0':
            path = STAGE0/'early_diagnostics.json'
            verify(path,registration['inputs'][str(path.relative_to(CODE))])
            old = read(path)['expression']['raw']['copy_last']
            if any(self.copy[k] != v for k,v in old.items()):
                raise ValueError('Copy-last differs from original stage0')
        self.start = stages[0].z[rows[0]]
        self.rows = rows[0]
        tmp = Path(self.enter_context(TemporaryDirectory(dir=folder)))
        self.mean = np.memmap(tmp/'mean',mode='w+',dtype='f4',shape=self.x.shape)
        self.control = np.memmap(tmp/'control',mode='w+',dtype='f4',shape=self.x.shape)
        for i in range(0,len(self.start),64):
            self.mean[i:i+64] = self.decoder.decode(self.start[i:i+64],batch_size=64)
        self.provenance = dict(inputs=provenance,decoder=self.decoder.model_id,
                               output_genes_sha256=registration['inputs']['encoder_decoder_v1/model/output_genes.txt'],
                               copy=self.copy,truth_rate=self.rate,score_seed=0,predict_seed=17,output_seed=17,
                               target_sum=10000,positive_mode='sample',batch_size=64)
        save(folder/'controls.json',self.provenance)

    def decode(self,pred):
        return transfer_with_fixed_decoder(self.decoder,self.x,self.start,pred.z.numpy(),pred.weight.numpy(),
                                           *_streams(17),renormalize_target_sum=10000.)

    def measure(self,pred,folder,*,null=None):
        output = self.decode(pred)
        matrix, idx = output.expression, output.source_indices
        hashes = csr_hashes(matrix)
        if null is not None:
            replay = self.decode(null)
            np.testing.assert_array_equal(replay.source_indices,idx)
            if csr_hashes(replay.expression)!=hashes or replay.pre_resample_ess!=output.pre_resample_ess:
                raise ValueError('Zero calibration differs from legacy CP10K')
            del replay
        scores = _scores(self.scorer,matrix)
        end = pred.z.numpy()
        for i in range(0,len(idx),64):
            r = idx[i:i+64]
            self.control[i:i+64] = self.decoder.decode(end[r],batch_size=64)
        controls = dict(C=_variogram(self.control,self.truth,0))
        for i in range(0,len(idx),64):
            r = idx[i:i+64]
            self.control[i:i+64] = np.maximum(0,self.x[r].toarray()+self.control[i:i+64]-self.mean[r])
        controls['C_residual'] = _variogram(self.control,self.truth,0)
        checks = check_expression(scores,controls,self.copy,self.rate)
        sums = np.asarray(matrix.astype('f8').expm1().sum(axis=1)).ravel()
        sparse.save_npz(folder/'expression.npz',matrix,compressed=False)
        np.savez(folder/'ancestry.npz',source_index=idx,archive_row=self.rows[idx])
        return dict(scores=scores,css_controls=controls,checks=checks,passed=all(checks.values()),
                    csr=hashes, ancestry_sha256=array_sha(idx), pre_resample_ess=output.pre_resample_ess,
                    cp10k_median=float(np.median(sums)),cp10k_max_error=float(np.max(abs(sums-10000))),
                    null_expression_and_ancestry_bit_exact=True if null is not None else None)
