import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('adapter_server',ROOT/'scripts/serve_qwen35_adapters.py')
server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)


class OptionalBinderTests(unittest.TestCase):
    def test_cli_three_roles(self):
        args=['server','--base-model','base','--decision-adapter','decision','--observer-adapter','observer','--writer-adapter','writer']
        with patch.object(sys,'argv',args),patch.object(server,'AdapterService') as service,patch.object(server,'ThreadingHTTPServer') as http:
            server.main()
            self.assertEqual(set(service.call_args.args[1]),{'decision','observer','writer'})
            http.return_value.serve_forever.assert_called_once()

    def test_cli_four_roles(self):
        args=['server','--base-model','base','--decision-adapter','decision','--observer-adapter','observer','--writer-adapter','writer','--binder-adapter','candidate']
        with patch.object(sys,'argv',args),patch.object(server,'AdapterService') as service,patch.object(server,'ThreadingHTTPServer'):
            server.main()
            self.assertEqual(set(service.call_args.args[1]),{'decision','observer','writer','binder'})
            self.assertEqual(service.call_args.args[1]['binder'],Path('candidate').resolve())

    def test_launcher_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fake=root/'capture-python'
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n');fake.chmod(0o700)
            env=dict(os.environ,YIGRAPH_QWEN35_CONFIG=str(root/'absent.env'),YIGRAPH_QWEN35_PYTHON=str(fake),YIGRAPH_QWEN35_BASE_MODEL=str(root/'base'),YIGRAPH_QWEN35_BINDER_ADAPTER=str(root/'candidate'))
            for enable in ['0','1']:
                env['YIGRAPH_QWEN35_ENABLE_BINDER']=enable
                result=subprocess.run(['bash',str(ROOT/'scripts/run_qwen35_adapters.sh')],env=env,capture_output=True,text=True,check=True)
                args=result.stdout.splitlines()
                self.assertEqual('--binder-adapter' in args,enable=='1')
                if enable=='1':self.assertEqual(args[args.index('--binder-adapter')+1],str(root/'candidate'))


if __name__=='__main__':unittest.main()
