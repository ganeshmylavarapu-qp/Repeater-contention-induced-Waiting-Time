import sys,unittest
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from resource_figures import resource_data,fidelity_data,resource_figure,fidelity_figure
from model import fidelities

class ResourceFiguresTests(unittest.TestCase):
    def settings(self,top='chain',**changes):
        s=dict(n=5,topology=top,distance=100. if top=='chain' else 20.,t0=.5 if top=='chain' else .1,T=200.,alpha=.21,d1=.95,d2=.95,rho=.9,mem=.95,policy=0,samples=10,seed=7)
        s.update(changes);return s
    def test_counts_and_ratios(self):
        for top,total,ratio in [('chain',20,2),('star',16,2.5)]:
            r=resource_data(top,2,30).set_index('N').loc[5]
            self.assertEqual(r.Model_1_pairs,40);self.assertEqual(r.Model_2_pairs,total);self.assertEqual(r.Model_1_over_Model_2,ratio)
    def test_original_data_parity(self):
        expected={'chain':(.8801129409101379,.9128637133533989),'star':(.8197479679756214,.9431998256289184)}
        for top in expected:
            d=fidelity_data(self.settings(top),.1,(3000 if top=='chain' else 50,)).iloc[0]
            for m,e in zip((1,2),expected[top]):self.assertAlmostEqual(d[f'Model_{m}_average_fidelity'],e,places=12)
    def test_live_settings_and_storage(self):
        a=self.settings();x=fidelity_data(a,.1,(1000,3000))
        for changes in [{'t0':12.},{'T':50.},{'distance':150.},{'d1':.8},{'rho':.8},{'d2':.8},{'mem':.8}]:
            y=fidelity_data(dict(a,**changes),.1,(1000,3000))
            self.assertTrue(np.all(y.Model_2_average_fidelity<x.Model_2_average_fidelity),changes)
        y=fidelity_data(dict(a,t0=12.),.1,(1000,3000))
        np.testing.assert_array_equal(y.Model_2_provisioning,x.Model_2_provisioning)
        y=fidelity_data(a,10.,(1000,3000));self.assertTrue(np.all(y.Model_2_average_fidelity<x.Model_2_average_fidelity))
    def test_single_schedule_agrees_with_star_app(self):
        a=self.settings('star')
        for policy in (0,1):
            a['policy']=policy
            d=fidelity_data(a,7.,(50,)).iloc[0]
            for m in (1,2):
                expected=fidelities(model=m,m=50,deltas=(7.,),**a)['best'][0]
                self.assertAlmostEqual(d[f'Model_{m}_average_fidelity'],expected,places=12)
    def test_typography_and_current_labels(self):
        fig=resource_figure(resource_data('chain',2,30),'chain')
        self.assertEqual(tuple(fig.get_size_inches()),(13.,4.8))
        self.assertEqual(fig.axes[0].xaxis.label.get_fontsize(),12)
        self.assertEqual(len(fig.axes[1].lines),1)
        self.assertTrue(all(s.get_visible() for ax in fig.axes for s in ax.spines.values()));plt.close(fig)
        settings=self.settings(n=4,distance=83.)
        fig=fidelity_figure(fidelity_data(settings,.1,(0,10,100)),settings)
        self.assertEqual(tuple(fig.get_size_inches()),(7.,5.))
        self.assertIn('N = 4, L = 83 km',fig.axes[0].get_title())
        self.assertEqual(fig.axes[0].xaxis.label.get_fontsize(),12);plt.close(fig)
