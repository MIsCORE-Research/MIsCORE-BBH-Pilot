import os,sys,pathlib,subprocess,json,hashlib,urllib.request,argparse
ap=argparse.ArgumentParser();ap.add_argument('--dir',type=pathlib.Path,required=True);a=ap.parse_args();root=a.dir.resolve();root.mkdir(exist_ok=True)
venv=root/'external_venv';subprocess.run([sys.executable,'-m','venv',str(venv)],check=True)
py=venv/'bin/python'
subprocess.run([str(py),'-m','pip','install','-q','--upgrade','pip','setuptools','wheel'],check=True)
subprocess.run([str(py),'-m','pip','install','-q','numpy==2.5.5','scipy==1.18.1','lalsuite==8.0.2','pyseobnr==0.3.7','gwsurrogate==1.2.0'],check=True)
repo=root/'teobresums_dali'
if not repo.exists():subprocess.run(['git','clone','https://bitbucket.org/teobresums/teobresums.git',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'checkout','0a7db36ff0e4ab216ac2b67d93276bbb38a49bdf'],check=True)
if not pathlib.Path('/usr/include/gsl/gsl_math.h').exists():
    if os.geteuid()!=0:raise RuntimeError('Install libgsl-dev with your operating system package manager before --full')
    subprocess.run(['apt-get','update','-qq'],check=True)
    subprocess.run(['apt-get','install','-y','-qq','libgsl-dev'],check=True)
subprocess.run([str(py),'setup.py','build_ext','--inplace'],cwd=repo/'Python',check=True)
nrhyb=root/'NRHybSur3dq8.h5'
if not nrhyb.exists():urllib.request.urlretrieve('https://zenodo.org/record/3348115/files/NRHybSur3dq8.h5',nrhyb)
assert hashlib.md5(nrhyb.read_bytes()).hexdigest()=='b42cd577f497b1db3da14f1e4ee0ccd1'
(root/'external_environment.json').write_text(json.dumps({'python':str(py),'dali_dir':str(repo/'Python'),'nrhyb_file':str(nrhyb)}))
