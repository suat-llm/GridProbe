import sys, types, unittest, os
root = os.getcwd(); sys.path.insert(0, root)
pkg = types.ModuleType('tests'); pkg.__path__ = [os.path.join(root, 'tests')]; sys.modules['tests'] = pkg
r = unittest.TextTestRunner(verbosity=int(os.environ.get('V', '1'))).run(unittest.defaultTestLoader.discover(os.path.join(root, 'tests')))
sys.exit(not r.wasSuccessful())
