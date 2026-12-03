# APPROVAL LOG (protocol v2)

2026-11-15 (JST): the user approved the draft protocol v2 for training and authorised the start of batch 1 (21 runs: L_R2, N_R2, U, Jft_R2, L-local-m, L-global-m, L_R2 with utilisation-consistent loss; 3 seeds each). Batch 2 stays disabled until the user confirms its content after batch 1. Earlier user decisions the draft implements: ds2 dataset for all three families, true-modulus utilisation, main-member governing set, service-level design-tied loads, real dead load in training and testing, sampler R2 with independent-line kind, HL-93 evaluation loads, J-scratch with one seed. Items still to be completed before any sealed split is opened: see FREEZE_CHECKLIST_v2.md (risk adapter, statistics test on v2 files, FREEZE_v2.json gating). Development evaluation sets were rebuilt on 2026-11-15 (adds base_geom / case_hash fields; same structures and case counts) before any training started; hashes in eaai_v2/data/dev/dev_manifest.json.

SHA-256 of protocol files at approval:
7f0a6d073748e853c4c2b318b3cae60a980cc4ff6527365e1320b1ddb58b19b5  eaai_v2/protocol/APPROVAL_LOG.md
4cdf755d6f4eb3f86b3575845fc0a0dfcb010a19dad2fd0f3a42b95b72fc445d  eaai_v2/protocol/CHANGES_FROM_V1.md
dfff3148ff9a58e5a73bc3156fab672863f8db50a616c6c08719711921d1655d  eaai_v2/protocol/ENDPOINTS_v2.md
307236c38129412d6a552620bf72df6b1332a16b73e9a669078fca38722cd1e9  eaai_v2/protocol/FREEZE_CHECKLIST_v2.md
223eb09c7f4fbef093beb59215ee3f2e56739ca2d87923feb37a311c14f8e1bc  eaai_v2/protocol/RISK_PROTOCOL_v2.md
d98e4cda7ffbe1e93bf24bfaa09212749361e099fd76799fd199081d3407f961  eaai_v2/protocol/TRAINING_PROTOCOL_v2.md
679a198027954da67d85d8d8586890e32e0b6131fab11ebe6f0dc9fb549f5b3b  eaai_v2/protocol/RUN_MATRIX_v2.csv

SHA-256 of v2 code at launch:
8d0e5dccb3cec1df6b768c0484a1c6c0b05f7f834a6be717af727fcec53e7e66  code/eaai2_abl_train_L.py
575be3a1e3e0381ccc23cb2dde189283892265af7e885f0aeebd15a7ff88298e  code/eaai2_abl_validate_L.py
2a92dea0a152d2cd28f9f02dc8106f76d4fcbc4d47102fe8ef4523dc6b98fa36  code/eaai2_build_dev_L.py
1e3c3526c5386ee1fc1ed970395791a3928ebb9b90b9537f0899d7104fded2de  code/eaai2_build_final_L.py
d0b804b1d884adbc192aef2f4976b7c6acbde5d523013bd25dbd01ae9b3f7515  code/eaai2_checks_L.py
a83e041a7921b2f842d87cf31485be888dbc10b6cbdf7d055764ab351edbaeca  code/eaai2_common_L.py
00306d624996b2963f0f6874d1ca69f20123e7c96818b8e9cb4d1cd2c6bd44d7  code/eaai2_evalcore_L.py
a4bb49a6ebc836968ccb3fdafffa1b911ea9917048b8800fae1058a67672b645  code/eaai2_final_checks_L.py
7f61e77d054453d877548e00932ff98a05ae092093ab6aa34c145580efa589e3  code/eaai2_launch_L.py
88130f4f293acf0a55d05caeed5c2017f0e5278607e491478cdecfbc2f103a87  code/eaai2_loads_L.py
27a06aa1ee37a02487f0612fc584839af2fcc030a013b47487d796c0361b3e11  code/eaai2_metrics_L.py
5e305e59ce072e5c5e8861cb84e5399002258627631305454f337e05e178be6c  code/eaai2_paired_dev_L.py
06ceebf0beefe59a565909198838771ea0ca719d0eb4ddffb0b69cd747b6ebcc  code/eaai2_predict_L.py
23beddbe96f02824026cee35079917b7638bcb061bdcaf7d043bfc4db3eec632  code/eaai2_runmatrix_L.py
9294a4692c0a087f54a9a93d3d5220d7bea5635da0333efa087c179241ef9137  code/eaai2_train_L.py
7605b982890dd58372863aa44006375029bbfe72ac560369944fba308d16f2a9  code/eaai2_validate_L.py
8c716012452c37406138e3cdf4096b8cc0b82484ed8e50a4522a5fd858efe465  code/real_force2_L.py
d2b5e60953033afb9165eb29bcc3553b2b2192edf76f43b838b0dac7aead32e0  code/ds2_loads_L.py
8363f6449b69c05c040d43acbea392d58554ce453622458c25bfdac642cd7161  code/ds2_hl93eval_L.py

2026-11-15 (JST), after launch: three entry points that are not used by training or validation received the sealed-data gate (refuse --sealed unless FREEZE_v2.json exists, is approved, and checkpoint hashes match). Frozen training/validation files verified unchanged. New hashes:
41c20b64b9dca941c72331cfe204716474f65bf5661f7a595fb5772b89d82402  code/eaai2_predict_L.py
ec8cc9308b78951816089272afb57d22dc37fb659e42bc14077f7a2c893b0301  code/eaai2_build_final_L.py
841130dc3b1b87d04c6f22689fd4fb2eb658d563cfa47ac7b7083624093fcdfa  code/eaai2_final_checks_L.py
118a2b8823af0b28070b5602aeabc45e58fab91e06f598b557fa77aa5be846ed  code/eaai2_risk_L.py
d1870a2db50fdf7c16af4d84269d1011b4c4711cef0c47e62037cef64ff9a1c3  code/eaai2_stats_L.py
d956a29b5384778fdf8ac5fb03918445d26acb2973e9e3aa8863ff57174d6a37  code/eaai2_freeze_L.py
de0e97cd0607d5596bda948f27bc1a3a7385cb43a6614963ae3f186e84fa003b  code/eaai2_posttrain_L.py

2026-11-17 (JST), batch 2 amendment. Author approvals in conversation: 2026-11-16 add FE timing reference and graph-Transformer baseline T (1 seed); run both StructGNN controls SN (published-style native) and SD (displacement-only supervision) with 1 seed each, supplementary only; 2026-11-17 "做路线一，然后和第二批一起做，开始第二批" (start batch 2; deflection-from-forces analysis in parallel). Batch 2 = all batch-2 rows of RUN_MATRIX_v2.csv enabled + group 9 (T, SN, SD), in the NEW file RUN_MATRIX_v2_batch2.csv (RUN_MATRIX_v2.csv unchanged); launcher code/eaai2_launchx_L.py (frozen eaai2_launch_L.py imported unchanged), --ext_last --max_conc 4. SN and SD use the published optimiser (constant Adam 5e-5), not the protocol schedule; they and T are single-seed and have no extension rows. Statistics on the full development set use code/eaai2_statslean_L.py (run_stats unchanged; memory only). New files (SHA-256):
1c2f6786abff6a0a8255ec03ee4c02ae8fc80b3caf4f9be631d3064b27f88cce  eaai_v2/protocol/RUN_MATRIX_v2_batch2.csv
13c9799c0650a50a2bb8bb07e9ddd17328e8e152e6ab239a59d6f9d11c2fb995  code/eaai2_launchx_L.py
42e08fb4470234bfd8d14d2fb12e5dc828c791aefd493412dc0abcff2cc18341  code/eaai2_gtmodel_L.py
57e3485ead1b5e23b92c5140aa84d704b3a6152fe0339d7721ca82236f11e97b  code/eaai2_gt_train_L.py
d46b161210dc4ea4f8a960f688df766dd3ce1a4711609f1bfe55f10c01a0101c  code/eaai2_gt_validate_L.py
72e62e10184ce9d4e2a43a49dd6c6ff6ee8cc5e44554c4a1f0117c210bba8812  code/eaai2_snative_train_L.py
e93372133c9f6af169c8e80c67e9110e00c9a533baa835b6a389633a24027683  code/eaai2_sgdisp_L.py
4f505ce5f1e611d306b055a9ff70e70db2e5ff03d7adf42c30b5d95aac90cf14  code/eaai2_sgdisp_train_L.py
b990343026cfd9e8943cb5e3d23d3c8e7a23d7f06cfae02f827eba1490702814  code/eaai2_sgdisp_validate_L.py
79c9a5145e17f730601b3245c8e988d084003ff48dd9fdfaacfc8a416e6821ae  code/eaai2_posttrainx_L.py
692e755072cc3260f99716a841a9e97f5bb93341ecb339d2a817f7f8e6f2d1bd  code/eaai2_fe_timing_L.py
322878e7fb0b7d1436cc5a90d6363e4d79c49b103955019c4ca51277cb256245  code/eaai2_statslean_L.py

2026-11-20 (JST), batch 4 amendment (deviation from the extension rule). After the development-set evaluation of the 150-epoch extensions (eaai_v2/results/posttrain_dev_ext/stats_ext.json; exploratory) showed that all compared models except the local-only ablation improve by 20-50 % from 75 to 150 epochs, the author approved in conversation ("可以的，第二种把") making the 150-epoch budget the main comparison and training, from scratch for 150 epochs, the seeds for which the extension rule had NOT triggered (parent's selected checkpoint not the 100 % one): L s2, N s1, Lutil s0, Lloc s0 and s2, F s0 and s1, G s0 and s1, T s1. Settings identical to the batch-2/3 extension rows (lr 3e-4, cosine schedule, G with sqrt_rin). Jft (36-epoch fine-tune) is not extended. The paper must state that these runs bypass the rule, report both 75- and 150-epoch results, and describe 150 epochs as a fixed budget, not as convergence. Launcher: code/eaai2_launchx3_L.py (unchanged) --groups 1 --max_conc 2 --logdir eaai_v2/logs/launcher4. New file (SHA-256):
9ff966f065b65ba8bebddbdec1c30ae5b48540593908062c98afbaa53011c17e  eaai_v2/protocol/RUN_MATRIX_v2_batch4_ext_balance.csv
