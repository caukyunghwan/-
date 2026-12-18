@echo off
chcp 65001 > nul
rem 챌린지 3 · e39 (블록마다 합성곱 4개, 200에폭) 이어 학습. 더블클릭하면 시작/이어하기.
rem 에폭마다 tmp\runs\e39_c3x4deep4_ema_s40_aspect_full_ep200\ckpt.pkl 에 저장 → 꺼져도 다시 실행하면 마지막 저장 에폭부터 이어짐.
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
py -3.14t -c "import numpy" 2>nul
if errorlevel 1 goto nopy
if exist "tmp\runs\e39_c3x4deep4_ema_s40_aspect_full_ep200\ckpt.pkl" goto data
echo 저장 상태 조각을 합치는 중...
py -3.14t -c "import glob,hashlib; fs=sorted(glob.glob(r'tmp\runs\e39_c3x4deep4_ema_s40_aspect_full_ep200\ckpt.pkl.part*'),key=lambda s:int(s.rsplit('part',1)[1])); b=b''.join(open(f,'rb').read() for f in fs); assert hashlib.md5(b).hexdigest()=='992f38ca679215323a9e1a0f31a46388', 'ckpt 조각이 깨짐'; open(r'tmp\runs\e39_c3x4deep4_ema_s40_aspect_full_ep200\ckpt.pkl','wb').write(b); print('합침', len(b))"
if errorlevel 1 goto bad
:data
py -3.14t -c "import hashlib,sys; h=hashlib.md5(open(r'data\train.npz','rb').read()).hexdigest(); sys.exit(0 if h=='31a7bffb25954a615472506d674e5d6a' else 1)" 2>nul
if errorlevel 1 goto nodata
echo %date% %time% 시작 >> train_log.txt
py -3.14t scripts\train.py e39_c3x4deep4_ema_s40_aspect_full_ep200 arch=c3x4deep4 epochs=200 holdout=0 ema=0.999 S=40 R=8.1 prep_slant=1 prep_aspect=0.5 aug_rot=50 aug_shear=0.6 aug_aspect=0.6 aug_noise=0.45 aug_p_crop=0.15 aug_p_erase=0.15 aug_p_diag=0.15 aug_p_strokes=0.2 aug_p_curves=0.2 aug_p_persp=0.3 aug_p_blurthr=0.25 aug_p_gauss=0.15 prep_robust=1 prep_med=2 aug_p_lines=0.4 aug_lines_k=4 aug_lines_wlo=2 aug_lines_whi=7 aug_p_clump=0.3 aug_clump_smax=5 aug_p_dilate=0.35 aug_p_dilate2=0.4 seed=0 2>&1 | py -3.14t -c "import sys; f=open('train_log.txt','a',encoding='utf-8'); [(print(l,end='',flush=True), f.write(l), f.flush()) for l in sys.stdin]"
echo %date% %time% 끝 >> train_log.txt
pause
exit /b 0
:nopy
echo [오류] Python 3.14 free-threaded (python3.14t) 또는 numpy 가 없습니다. 사용법.txt 1단계를 먼저 하세요.
pause
exit /b 1
:nodata
echo [오류] data\train.npz 가 없거나 수업에서 받은 파일과 다릅니다. 사용법.txt 1-2단계를 보세요.
pause
exit /b 1
:bad
echo [오류] ckpt 조각을 합치지 못했습니다. 저장소를 다시 받아 주세요.
pause
exit /b 1
