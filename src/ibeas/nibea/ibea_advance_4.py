import types

import numpy as np

from pymoo.core.population import Population
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.util.misc import find_duplicates, has_feasible
from pymoo.util.randomized_argsort import randomized_argsort
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance

from ibeas.nibea.custominfill import CustomInfill
from ibeas.nibea.temppopmethod import TempPopMethod
from ibeas.nibea.selectpopmethod import SelectPopMethod
from ibeas.nibea.envselectionmethod import EnvSelectionMethod
from ibeas.nibea.scores import CalcScore
from ibeas.nibea.util import Advance4Util
#from ibeas.nibea.nibea_util import EnvSelectionMethod

#from ibea_util import IBEAUtilsOriginalHV as ibu
from util.misc import get_caller_function





class Advance4Base:
    """
    Base class with core logic for population fitness updates and selection initialization.
    Provides common functionality for fitness assignment, population merging, 
    and selection method dispatch in MOEAs.
    """

    @staticmethod
    def selection(**kwargs):
        from ibea_selection import nibea_binary_tournament
        #from ibea_selection import dom_first_binary_tournament
        print('...Using custom selection')
        return TournamentSelection(func_comp=nibea_binary_tournament)
        #return TournamentSelection(func_comp=dom_first_binary_tournament)

    @classmethod
    def _initialize_advance(cls, algorithm, infills=None, **kwargs):

        # Ils concernent tous _advance, donc, bonne place pour les définir
        if not hasattr(algorithm, "fitm"):
            print('Attention: Default FitMin to True')
            algorithm.fitm = True
        if not hasattr(algorithm, "sc_method"):
            print('Attention: Default Score method')
            algorithm.sc_method = "2"
        if not hasattr(algorithm, "env_sel_method"):
            print('Attention: Default ENV Selection')
            algorithm.env_sel_method = "exact"
        if not hasattr(algorithm, "sel_pop"):
            print('Attention: Default Sel pop')
            algorithm.sel_pop = "2"
        if not hasattr(algorithm, "temp_pop"):
            print('Attention: Default Temp pop')
            algorithm.temp_pop = "0"
        if not hasattr(algorithm, "exact_method"):
            print('Attention: Default Exact method')
            algorithm.exact_method = "epsilon"

        print(f"...Using adaptive_k: {hasattr(algorithm, 'adaptive_k')}")
        print(f"...Using FitMin: {algorithm.fitm}")
        print(f"...Using TempPopMethod: {algorithm.temp_pop}")
        print(f"...Using SelectPop: {algorithm.sel_pop}")
        print(f"...Using EnvSelectionMethod: {algorithm.env_sel_method}")
        print(f"...Using sc_method: {algorithm.sc_method}")
        print(f"...Using exact_method: {algorithm.exact_method}")

        # Compute and set Fitness
        _F = algorithm.pop.get("F")
        Ff = Advance4Util.calc_scores(algorithm, _F)
        algorithm.pop.set("Fit", Ff)

        #algorithm.pop.set("FitCumul", Ff)
        if algorithm.fitm:
            algorithm.pop.set("FitMin", Ff)
        #TODO: not used yet 11/06/2025
        algorithm.pop.set("FitLife", np.zeros(len(algorithm.pop)))

        # Compter le nombre de fois d'appel de sel_pop (et déduire par la suite env_sel)
        algorithm.count_sel_pop = 0

    @staticmethod
    def _temp_pop(algorithm, infills, **kwargs):
        if algorithm.temp_pop == '2':
            TempPopMethod._temp_pop_2(algorithm, infills, **kwargs)
        elif algorithm.temp_pop == '1':
            TempPopMethod._temp_pop_1(algorithm, infills, **kwargs)
        else : # '0', ...
            TempPopMethod._temp_pop_0(algorithm, infills, **kwargs)

    @classmethod #Not used yet. Ne doit pas avoir pasx et pasy comme params...
    def calc_fitness(cls, algorithm, _F):
        return Advance4Util.calc_scores(algorithm, _F)

    @staticmethod
    def do_sel_pop(algorithm, _F, FfSorted, fn1):
        sel_pop = algorithm.sel_pop
        if  (sel_pop == "0") or (fn1 == algorithm.init_pop_size):
            SelectPopMethod.sel_pop0(algorithm, _F, FfSorted)
        elif sel_pop == "1":
            SelectPopMethod.sel_pop1(algorithm, FfSorted, fn1)
        elif sel_pop == "3": #Remove worst
            SelectPopMethod.sel_pop3(algorithm, FfSorted, fn1)
        elif sel_pop == "4": #select best and continue with ranking
            SelectPopMethod.sel_pop4(algorithm, FfSorted, fn1)
        else: #sel_pop == "2": #select best
            SelectPopMethod.sel_pop2(algorithm, FfSorted, fn1)

    @staticmethod
    def do_env_selection(algorithm, _F, FfSorted, fn1):
        env_sel_method = algorithm.env_sel_method
        if env_sel_method == "0":
            EnvSelectionMethod.method0(algorithm, _F, FfSorted, fn1)
        elif env_sel_method == "1":
            EnvSelectionMethod.method1(algorithm, _F, FfSorted, fn1)
        elif env_sel_method == "2":
            EnvSelectionMethod.method2(algorithm, _F, FfSorted, fn1)
        elif env_sel_method == "rand":
            EnvSelectionMethod.method_rand(algorithm, _F, FfSorted, fn1) # -
        elif env_sel_method == "crowd":
            EnvSelectionMethod.method_crowd(algorithm, _F, FfSorted, fn1)
        elif env_sel_method == "exact":
            EnvSelectionExactMethod.method_exact(algorithm, _F, FfSorted, fn1)
        elif env_sel_method == "rank":
            EnvSelectionMethod.method_rank(algorithm, _F, FfSorted, fn1)
        elif env_sel_method == "inv":
            EnvSelectionMethod.method_inv(algorithm, _F, FfSorted, fn1)
        else: # default
            EnvSelectionMethod.method_exact(algorithm, _F, FfSorted, fn1)


class Advance4Common(Advance4Base):

    @classmethod
    def update_population_fitness(cls, algorithm):
        Ff = Advance4Util.calc_scores(algorithm)
        #algorithm.pop.set("Fit", Ff)
        #
        #TODO: idea "id-1"
        #algorithm.pop.set("FitCumul", ...)
        #algorithm.pop.set("FitLife", ...)
        if algorithm.fitm:
            fmin = algorithm.pop.get("FitMin") # TODO: exist pr t lé pts ?
            algorithm.pop.set("FitMin", np.minimum(fmin, Ff))
            algorithm.pop.set("Fit", np.minimum(fmin, Ff))
        else:
            algorithm.pop.set("Fit", Ff)

        fl = algorithm.pop.get("FitLife") + 1
        algorithm.pop.set("FitLife", fl)
        #print(f"fl: ({algorithm.n_iter})", np.sort(fl))

        #LOG
        #fit_arr = algorithm.pop.get("Fit")
        #print("Fitness: ", fit_arr)
        #unique_elements, counts = np.unique(fit_arr, return_counts=True)
        #print("Unique elements:", unique_elements)
        #print("Counts:", counts)


    @classmethod
    def _advance(cls, algorithm, infills=None, **kwargs):
        '''
        . Obtain the next population.
        . Merge the offsprings with the current population
        . Do fitness assignement for the new pop after the merge: P+P'
        . Start environment selection
        . algorithm.pop : current population
        . infills       : offspring
        '''

        # the current population; backup copy.
        pop = algorithm.pop
        #print("len(infills)=", len(infills))
        # idea "id-1"
        if algorithm.fitm:
            fills.set("FitMin", np.zeros(len(infills)))
        infills.set("FitLife", np.zeros(len(infills)))

        # Add infills to history
        algorithm.Finfills_archive = infills.get("F")

        #print("Ff FitMin before merge: ", algorithm.pop.get("Fit"))

        # Intermediate pop: merge (P + infills) or other... Att pr l'appel ds NIBEA+
        cls._temp_pop(algorithm, infills, tech='2')
        #Now algorithm.pop = merge (P + infills)
        #FitLife initialized inside some of temp pop
        #We can alternativly do it by checking if an indiv has no FitLife value. Better(?)

        _F = algorithm.pop.get("F") # After the merge (see pop for the original) 
        # Calculate the fitness of the temp pop after the merge: P+P'
        Ff = Advance4Util.calc_scores(algorithm, _F)
        #print("Ff after merge: ", Ff)
        #LOG
        #if (-1)*np.sum(Ff) < len(algorithm.pop):
        #    print("\nlog: ", (-1)*np.sum(Ff))
        #LOG
        #print("\nlog: ", (-1)*np.sum(Ff))

        # idea "id-1"
        if algorithm.fitm:
            Ff = np.minimum(Ff, algorithm.pop.get("FitMin"))
            #print("Ff FitMin after merge: ", Ff)

        #Inutile pour sel_pop0 mais à faire pour sel_pop2 !
        if algorithm.fitm:
            algorithm.pop.set("FitMin", Ff)
        algorithm.pop.set("Fit", Ff)



        ###### SURVIVAL (Environment selection)
        # L'objectif de l'env selection est de sélectionner par la new merged pop les
        # individus ayant la plus grande fitness.
        # Le but est de sélectioner pop_size individus. Pour cela, on cherche tous les
        # individus avec la fitness max. Si ce nombre est inférieur à pop_size, alors
        # on prend tous ces individus puis on complète avec les individus suivant ayant
        # une fitness plus petite (SelectPop).
        # S'il est supérieur, on prend les pop_size individus en utilisant l'une des techniques
        # de l'envi selection.

        itt = 1000
        if False:
        #if (algorithm.n_iter % itt == 0):
            #Voir NSGA2
            print("Attention: utilisation d'un technique itt")
            from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
            survival = RankAndCrowding()
            pp = algorithm.pop
            pp.set("rk", np.arange(len(pp)))
            rk = pp.get("rk")
            algorithm.pop = survival.do(algorithm.problem, pp,
                              n_survive=algorithm.init_pop_size,
                              algorithm=algorithm)
            rk1 = algorithm.pop.get("rk")
            #print(rk, rk1, np.setdiff1d(rk, rk1))
            #print(algorithm.pop.get("rank"))
            algorithm.eliminated_tab = pp.get("F")[np.setdiff1d(rk, rk1)]
        else:
            FfSorted, fn1 = Advance4Util.get_sorted(Ff) # Les bons points se trouvent à la fin.
            #print("fn1: ", fn1)
            #TODO Tester si Ff[FfSorted][last]!=0 pr faire des choses.
            # Inclut tous les individus avec fitness nulles (si exist sinon le max) dans la nouvelle population.
            #if fn1 >= algorithm.init_pop_size:
            if (len(algorithm.pop) - fn1) < algorithm.init_pop_size:
                algorithm.count_sel_pop = algorithm.count_sel_pop + 1

                #idea: update K with n_iter
                #if hasattr(algorithm, "adaptive_k"):
                    #algorithm.K = np.maximum(0, algorithm.K - algorithm.termination.perc)
                    #algorithm.K = algorithm.K + algorithm.termination.perc
                    #print("----algorithm.K", algorithm.K)

                cls.do_sel_pop(algorithm, _F, FfSorted, fn1)
            else:
                #if hasattr(algorithm, "adaptive_k"):
                    #algorithm.K = algorithm.K + algorithm.termination.perc
                    #print("++++algorithm.K", algorithm.K)
            # Prendre à partir du 1er fitness = 0, donc, len(pop) > pop_size. Continuer le survival par la suite.
                cls.do_env_selection(algorithm, _F, FfSorted, fn1)

        #TODO Inutile peut être (?). Les individus ont déjà 'fit' calculée à partir de la pop augmentée:
        # doit-on recalculer avec la new pop ou laisser les anciens?
        #Pour l'instant, ne pas recalculer
        if False:
            #fit est utilisée dans la génération d'un offspring, la recalculer ou pas l'influence donc!
            cls.update_population_fitness(algorithm)

        ##idea: update K with n_iter
        if hasattr(algorithm, "adaptive_k"):
        #if algorithm._adaptive_k:
            #algorithm.K = algorithm.K + algorithm.termination.perc
            algorithm.K = algorithm.K + (algorithm.count_sel_pop - algorithm.n_iter/2)/(algorithm.count_sel_pop+1)

        # LOG: some stats for debugging
        if False:
            #LOG: HV
            from pymoo.indicators.hv import HV
            indh = HV(ref_point=algorithm.problem.nadir_point())
            hv = indh(algorithm.pop.get('F'))
            #print(f"NIBEA: gen = {algorithm.n_gen} Hv = {hv:.{5}f}")

            from pymoo.indicators.igd import IGD
            pf = algorithm.problem.pareto_front()
            indigd = IGD(pf)
            igd = indigd(algorithm.pop.get('F'))
            #print(f"NIBEA: gen = {algorithm.n_gen} IGD = {igd:.{5}f}")

            print(f"NIBEA: gen = {algorithm.n_gen} Hv = {hv:.{5}f} IGD = {igd:.{5}f}")


#TODO: Intégrer NIBEA+ ici.
class AdvanceCustomInfill(Advance4Common):

    @staticmethod
    def _infill(algorithm, **kwargs):

        #return # No custom infill
        if not hasattr(algorithm, "inf"):
            algorithm.infill_name = ""
            return

        inf = getattr(algorithm, "inf")
        if inf is None:
            algorithm.infill_name = ""
            return

        print(f"...Using custom infills {inf}")

        #Contient les points générés par la méthode exacte si utilisée. A implémenter ou pas par chaqu méthode...
        algorithm.exact_generated_tab = []
        #Contient les points sélectionnés pour la méthode exacte (ensemble E)
        algorithm.exact_selected_tab = []

        if inf == '0':
            #Définit un autre _infill: mating using just the individuals with fitness=0
            #A utiliser avec _temp_pop = '0'
            algorithm._infill = types.MethodType(CustomInfill._custom_infill_0, algorithm)
            algorithm.infill_name = "0"
        elif inf == '0a':
            algorithm._infill = types.MethodType(CustomInfill._custom_infill_0a, algorithm)
        elif inf == '1':
            #Use exact method
            algorithm._infill = types.MethodType(CustomInfill._custom_infill_1, algorithm)
        elif inf == '1a':
            algorithm._infill = types.MethodType(CustomInfill._custom_infill_1a, algorithm)
            algorithm.infill_name = "1a"
        elif inf == '1aa':
            algorithm._infill = types.MethodType(CustomInfill._custom_infill_1aa, algorithm)
            algorithm.infill_name = "1aa"
        elif inf == '1b':
            algorithm._infill = types.MethodType(CustomInfill._custom_infill_1b, algorithm)
        else:
            print("WARNING: inf value not valid. No custom infill will be used.")



class AdvanceTT(AdvanceCustomInfill): #TODO
    @staticmethod
    def do_sel_pop(algorithm, _F, pop, psize, FfSorted, fn1): #TODO. See sel_pop_2
        '''
        This method selects the individuals with fitness score equal 0 (?) and then recalculates
        the scores of all the remaining individuals and then doing the selection again.
        '''
        off1  = pop[FfSorted[fn1:]]
        reste = pop[FfSorted[:fn1]]

        while len(off1) < psize:
            _Fr = reste.get("F")
            #print("Old FitMin reste: ", reste.get("FitMin"))
            Ffr = Advance4Util.calc_scores(algorithm, _Fr, reste)
            if algorithm.fitm:
                Ffr = np.minimum(reste.get("FitMin"), Ffr)
                reste.set("FitMin", Ffr)
            reste.set("Fit", Ffr)


            FfSorted, fn1 = Advance4Util.get_sorted(Ffr)
            #print("FfSorted reste", FfSorted)
            #print(fn1)
            m = np.maximum(len(reste) - (psize - len(off1)), fn1)
            #print(m)
            #off1 = Population.merge(off1, reste[FfSorted[m:]])
            off1 = Population.merge(reste[FfSorted[m:]], off1)
            reste = reste[FfSorted[:m]]
            #print(len(reste))
            if len(off1) >= psize or len(reste)==0:
                #off1 = off1[:psize]
                break
        if len(off1) > psize:
            off1 = off1[:psize]
        return off1
        #algorithm.eliminated_tab = reste.get("F")

    @staticmethod
    def do_env_selection__(algorithm, _F, FfSorted, fn1):
        pass

    @classmethod
    def _advance(cls, algorithm, infills=None, **kwargs):
        '''
        . L'idée est de prendre la pop actuelle avant le merge puis les infills
        . et tirer une partie de chacun avec l'env selection.
        . algorithm.pop : current population
        . infills       : offspring
        '''

        # the current population; backup copy.
        pop = algorithm.pop
        infills.set("FitMin", np.zeros(len(infills)))

        # Add infills to history
        algorithm.Finfills_archive = infills.get("F")

        pop_merged = Population.merge(algorithm.pop, infills)

        _F = pop_merged.get("F")
        # Calculate the fitness of pop_merged
        Ff = Advance4Util.calc_scores(algorithm, _F)
        if algorithm.fitm:
            Ff = np.minimum(Ff, pop_merged.get("FitMin"))
        #print("Ff FitMin after merge: ", Ff)

        #Inutile pour sel_pop0 mais à faire pour sel_pop2 !
        pop_merged.set("FitMin", Ff)
        pop_merged.set("Fit", Ff)

        pop_initial = pop_merged[:len(pop)]
        pop_infill  = pop_merged[len(pop):]

        ###### SURVIVAL (Environment selection)
        #TODO: L'idée est de prendre la pop actuelle avant le merge puis les infills
        # et tirer une partie de chacun avec l'env selection.
        Ff_1 = pop_initial.get("Fit")
        Ff_2 = pop_infill.get("Fit")
        #a = len(pop_initial)//2
        a = algorithm.init_pop_size // 2
        b = algorithm.init_pop_size - a
        if len(pop_infill) < b:
            a = a + (b - len(pop_infill))
            b = len(pop_infill)

        FfSorted, fn1 = Advance4Util.get_sorted(Ff_1)
        pop_initial = cls.do_sel_pop(algorithm, _F[len(pop_initial)], pop_initial, a, FfSorted, fn1) #TODO

        FfSorted, fn1 = Advance4Util.get_sorted(Ff_2)
        pop_infill = cls.do_sel_pop(algorithm, _F[len(pop_infill)], pop_infill, b, FfSorted, fn1)
        #pop_infill = pop_infill[FfSorted[(len(pop_infill)//2):]]
        #algorithm.eliminated_tab = _F[FfSorted[:algorithm.init_pop_size]]

        algorithm.pop = Population.merge(pop_initial, pop_infill)
        assert len(algorithm.pop) == algorithm.init_pop_size, f"error:{len(algorithm.pop)}"

        cls.update_population_fitness(algorithm)



#class Advance(Advance4Common): #Méthode de base
class Advance(AdvanceCustomInfill): #Définit un autre _infill
#class Advance(AdvanceTT):
    @classmethod
    def adv_name(cls):
        chain = ''
        for base in cls.__mro__:
            chain += f"{base.__name__}"
        #return chain
        return cls.__mro__[0].__name__ + cls.__mro__[1].__name__



