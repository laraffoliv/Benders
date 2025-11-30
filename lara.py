import numpy as np
import time
import matplotlib.pyplot as plt
from mip import Model, xsum, minimize, BINARY, CONTINUOUS, OptimizationStatus, CBC

# =============================================================================
# 1. CLASSE DE INSTÂNCIA (Gerador de Dados)
# =============================================================================
class CInstance:
    def __init__(self, ni=5, nt=10, zero_cost=False):
       
        gamma_map = {5: 200, 10: 300, 15: 500, 20: 1000}
        
        if ni not in gamma_map:
            
            gamma_map[ni] = 200 * (ni/5)

        np.random.seed(2025) 
        
        self.ni, self.nt = ni, nt
        self.I, self.T = range(ni), range(nt)
        
        
        self.d = np.random.randint(10, 46, (ni, nt))     # Demanda
        self.p = np.random.randint(20, 151, (ni, nt))    # Custo Produção
        self.f = np.random.randint(2000, 5000, (ni, nt)) # Setup
        self.h = np.floor(self.p * 0.10)                 # Estocagem
        
        self.gamma = np.full(nt, gamma_map.get(ni, 200)) # Vetor de Capacidade
        
        
        if zero_cost:
            self.p = np.zeros((ni, nt))
            self.h = np.zeros((ni, nt))
            
       
        self.c = {}
        for i in self.I:
            for l in self.T:
                for t in self.T:
                    if l <= t:
                        cost_holding = sum(self.h[i][r] for r in range(l, t))
                        self.c[i,l,t] = self.d[i][t] * (self.p[i][l] + cost_holding)

# =============================================================================
# 2. CLASSE BENDERS (Algoritmo Principal)
# =============================================================================
class BendersDecomposition:
    def __init__(self, inst):
        self.inst = inst
        self.master = None
        self.y = None
        self.w = None
        self.eta = None
        self.create_master_problem()

    def create_master_problem(self):
        inst = self.inst
        self.master = Model("Master", solver_name=CBC)
        self.master.verbose = 0 
        
        # Variáveis
        self.y = {(i,t): self.master.add_var(name=f"y_{i}_{t}", var_type=BINARY) for i in inst.I for t in inst.T}
        self.w = {(i,t): self.master.add_var(name=f"w_{i}_{t}", var_type=CONTINUOUS, lb=0.0) for i in inst.I for t in inst.T}
        self.eta = {i: self.master.add_var(name=f"eta_{i}", var_type=CONTINUOUS, lb=0.0) for i in inst.I}
        
        # Função Objetivo (Eq 25)
        self.master.objective = minimize(
            xsum(inst.f[i][t] * self.y[i,t] for i in inst.I for t in inst.T) + 
            xsum(self.eta[i] for i in inst.I)
        )
        
        # Restrições
        # (27) Capacidade Global
        for t in inst.T:
            self.master.add_constr(xsum(self.w[i,t] for i in inst.I) <= inst.gamma[t])
            
        # (28) Válida: Ativação mínima para atender demanda
        for i in inst.I:
            for t in inst.T:
                self.master.add_constr(xsum(self.y[i,l] for l in inst.T if l <= t) >= 1)

    # --- Subproblema de Viabilidade (SPF) ---
    def solve_spf(self, i, y_val, w_val):
        inst = self.inst
        model = Model(solver_name=CBC)
        model.verbose = 0
        
        x = {(l,t): model.add_var(lb=0.0) for l in inst.T for t in inst.T if l <= t}
        e_plus = {t: model.add_var(lb=0.0) for t in inst.T}
        e_minus = {t: model.add_var(lb=0.0) for t in inst.T}
        
        # Minimizar soma dos erros
        model.objective = minimize(xsum(e_plus[t] + e_minus[t] for t in inst.T))
        
        con_dem = {} # Restrição Demanda
        con_w = {}   # Restrição Estoque (Acoplamento)
        con_y = {}   # Restrição Setup
        
        for t in inst.T:
            con_dem[t] = model.add_constr(xsum(x[l,t] for l in inst.T if l <= t) == 1)
            
            # Estoque calculado vs Estoque proposto pelo Mestre + Erros
            lhs = xsum(inst.d[i][r] * x[l,r] for l in inst.T if l <= t for r in inst.T if r > t)
            con_w[t] = model.add_constr(lhs + e_plus[t] - e_minus[t] == w_val[i,t])
            
        for l in inst.T:
            for t in inst.T:
                if l <= t:
                    con_y[l,t] = model.add_constr(-x[l,t] >= -y_val[i,l])
                    
        model.optimize()
        
        if model.objective_value > 1e-4: 
            u = {t: con_dem[t].pi for t in inst.T}
            beta = {t: con_w[t].pi for t in inst.T}
            v = {(l,t): con_y[l,t].pi for l in inst.T for t in inst.T if l <= t}
            return False, model.objective_value, u, beta, v
        
        return True, 0, None, None, None

    # --- Subproblema de Otimalidade (SPD) ---
    def solve_spd(self, i, y_val, w_val):
        inst = self.inst
        model = Model(solver_name=CBC)
        model.verbose = 0
        
        x = {(l,t): model.add_var(lb=0.0) for l in inst.T for t in inst.T if l <= t}
        
        model.objective = minimize(xsum(inst.c[i,l,t] * x[l,t] for l in inst.T for t in inst.T if l <= t))
        
        con_dem = {}
        con_w = {}
        con_y = {}
        
        for t in inst.T:
            con_dem[t] = model.add_constr(xsum(x[l,t] for l in inst.T if l <= t) == 1)
            
            lhs = xsum(inst.d[i][r] * x[l,r] for l in inst.T if l <= t for r in inst.T if r > t)
            con_w[t] = model.add_constr(lhs == w_val[i,t])
            
        for l in inst.T:
            for t in inst.T:
                if l <= t:
                    con_y[l,t] = model.add_constr(-x[l,t] >= -y_val[i,l])
        
        status = model.optimize()
        
        if status == OptimizationStatus.OPTIMAL:
            u = {t: con_dem[t].pi for t in inst.T}
            beta = {t: con_w[t].pi for t in inst.T}
            v = {(l,t): con_y[l,t].pi for l in inst.T for t in inst.T if l <= t}
            return True, model.objective_value, u, beta, v
        else:
            return False, 0, None, None, None

    # --- Heurística Primal ---
    def heuristic_ub(self, y_fixed):
        
        inst = self.inst
        model = Model(solver_name=CBC)
        model.verbose = 0
        
        x = {(i,l,t): model.add_var(lb=0.0) for i in inst.I for l in inst.T for t in inst.T if l <= t}
        w = {(i,t): model.add_var(lb=0.0) for i in inst.I for t in inst.T}
        
        model.objective = minimize(
            xsum(inst.f[i][t] * y_fixed[i,t] for i in inst.I for t in inst.T) + 
            xsum(inst.c[i,l,t] * x[i,l,t] for i in inst.I for l in inst.T for t in inst.T if l <= t)
        )
        
        for i in inst.I:
            for t in inst.T:
                model.add_constr(xsum(x[i,l,t] for l in inst.T if l <= t) == 1)
                model.add_constr(xsum(inst.d[i][r] * x[i,l,r] for l in inst.T if l <= t for r in inst.T if r > t) == w[i,t])
                for l in inst.T:
                    if l <= t:
                        model.add_constr(x[i,l,t] <= y_fixed[i,l])
        
        for t in inst.T:
            model.add_constr(xsum(w[i,t] for i in inst.I) <= inst.gamma[t])
            
        status = model.optimize()
        if status in [OptimizationStatus.OPTIMAL, OptimizationStatus.FEASIBLE]:
            return model.objective_value
        return float('inf')

    
    def solve(self, time_limit=1000):
        print(f"Iniciando Benders ({self.inst.ni} itens, {self.inst.nt} periodos)...")
        start_time = time.time()
        UB = float('inf')
        LB = float('-inf')
        
        iter_count = 0
        cuts_opt = 0
        cuts_feas = 0
        
        # Fase de aquecimento: Primeira iteração resolve relaxado
        first_iter = True
        
        while (UB - LB) > 1e-4 and (time.time() - start_time) < time_limit:
            iter_count += 1
            
            # 1. Resolver Mestre (Relaxado na primeira iteração, Inteiro nas demais)
            if first_iter:
                status = self.master.optimize(relax=True)
                first_iter = False
            else:
                status = self.master.optimize()
            
            if status != OptimizationStatus.OPTIMAL:
                # Se mestre é inviável, paramos
                if iter_count == 1: print("Mestre inviável na raiz.")
                break
                
            current_master_obj = self.master.objective_value
            
           
            if not first_iter:
                LB = max(LB, current_master_obj)
                
            # Extrair solução do Mestre
            y_val = {(i,t): (1 if self.y[i,t].x > 0.5 else 0) for i in self.inst.I for t in self.inst.T}
            w_val = {(i,t): self.w[i,t].x for i in self.inst.I for t in self.inst.T}
            eta_val = {i: self.eta[i].x for i in self.inst.I}
            
            sigma = 0
            all_feasible = True
            
            # 2. Subproblemas
            for i in self.inst.I:
               
                is_feasible, spf_obj, u, beta, v = self.solve_spf(i, y_val, w_val)
                
                if not is_feasible:
                    all_feasible = False
                    cuts_feas += 1
                    # Adiciona Corte de Viabilidade (45)
                    expr = (xsum(u[t] for t in self.inst.T) + 
                            xsum(beta[t] * self.w[i,t] for t in self.inst.T) - 
                            xsum(v[l,t] * self.y[i,l] for l in self.inst.T for t in self.inst.T if l <= t))
                    self.master.add_constr(expr <= 0)
                else:
                    # Se viável, resolve SPD (Otimalidade)
                    is_opt, spd_obj, u, beta, v = self.solve_spd(i, y_val, w_val)
                    if is_opt:
                        sigma += spd_obj
                        
                        if eta_val[i] < spd_obj - 1e-4:
                            cuts_opt += 1
                            expr = (xsum(u[t] for t in self.inst.T) + 
                                    xsum(beta[t] * self.w[i,t] for t in self.inst.T) - 
                                    xsum(v[l,t] * self.y[i,l] for l in self.inst.T for t in self.inst.T if l <= t))
                            self.master.add_constr(self.eta[i] >= expr)
            
            # 3. Atualizar UB
            if all_feasible:
                
                real_cost = sum(self.inst.f[i][t]*y_val[i,t] for i in self.inst.I for t in self.inst.T) + sigma
                UB = min(UB, real_cost)
            else:
                
                heur_val = self.heuristic_ub(y_val)
                UB = min(UB, heur_val)
            
            # LOG DE EXECUÇÃO 
            gap_str = f"{(UB-LB)/UB*100:.2f}%" if UB != float('inf') and UB != 0 else "Inf"
            print(f"Iter {iter_count:3d} | LB: {LB:12.2f} | UB: {UB:12.2f} | Gap: {gap_str:>7} | Cuts(Opt/Feas): {cuts_opt}/{cuts_feas}", flush=True)

        total_time = time.time() - start_time
        final_gap = (UB - LB) / UB * 100 if UB != 0 and UB != float('inf') else 0.0
        return UB, LB, final_gap, total_time

# =============================================================================
# 3. MODELO MONOLÍTICO (Para Comparação)
# =============================================================================
def solve_monolithic(inst, time_limit=1000):
    model = Model("Monolithic", solver_name=CBC)
    model.verbose = 0
    
    y = {(i,l): model.add_var(var_type=BINARY) for i in inst.I for l in inst.T}
    x = {(i,l,t): model.add_var(lb=0.0) for i in inst.I for l in inst.T for t in inst.T if l <= t}
    w = {(i,t): model.add_var(lb=0.0) for i in inst.I for t in inst.T}
    
    model.objective = minimize(
        xsum(inst.f[i][l] * y[i,l] for i in inst.I for l in inst.T) + 
        xsum(inst.c[i,l,t] * x[i,l,t] for i in inst.I for l in inst.T for t in inst.T if l <= t)
    )
    
    for i in inst.I:
        for t in inst.T:
            model.add_constr(xsum(x[i,l,t] for l in inst.T if l <= t) == 1)
            model.add_constr(xsum(inst.d[i][r] * x[i,l,r] for l in inst.T if l <= t for r in inst.T if r > t) == w[i,t])
            for l in inst.T:
                if l <= t:
                    model.add_constr(x[i,l,t] <= y[i,l])
                    
    for t in inst.T:
        model.add_constr(xsum(w[i,t] for i in inst.I) <= inst.gamma[t])
        
    model.max_seconds = time_limit
    start = time.time()
    status = model.optimize()
    end = time.time()
    
    val = model.objective_value if status in [OptimizationStatus.OPTIMAL, OptimizationStatus.FEASIBLE] else float('inf')
    return val, end - start

# =============================================================================
# 4. EXECUÇÃO DOS EXPERIMENTOS
# =============================================================================
def run_experiment():
    # Instâncias 
    configs = [(5, 10), (10, 10)] 
    
    print(f"{'Inst':<10} | {'Method':<10} | {'UB':<12} | {'Time (s)':<10} | {'Gap (%)':<8}")
    print("-" * 65)
    
    results_time_benders = []
    results_time_mono = []
    
    
    for ni, nt in configs:
        inst = CInstance(ni, nt)
        
        # Benders
        bd = BendersDecomposition(inst)
        ub_b, lb_b, gap_b, time_b = bd.solve(time_limit=300)
        print(f"{ni}x{nt:<7} | Benders    | {ub_b:12.2f} | {time_b:10.2f} | {gap_b:.2f}")
        results_time_benders.append(time_b)
        
        # Monolithic
        print(f"Resolvendo Monolítico {ni}x{nt}...", flush=True)
        ub_m, time_m = solve_monolithic(inst, time_limit=300)
        print(f"{ni}x{nt:<7} | Monolithic | {ub_m:12.2f} | {time_m:10.2f} | -")
        results_time_mono.append(time_m)
        print("-" * 65)

    # Gráfico Simples
    if len(configs) > 1:
        plt.figure(figsize=(8, 5))
        indices = np.arange(len(configs))
        width = 0.35
        plt.bar(indices - width/2, results_time_benders, width, label='Benders')
        plt.bar(indices + width/2, results_time_mono, width, label='Monolítico')
        plt.xticks(indices, [f"{c[0]}x{c[1]}" for c in configs])
        plt.ylabel('Tempo (s)')
        plt.title('Comparação de Desempenho')
        plt.legend()
        plt.show()

    # 2. Rodada Zero Cost (Stress Test)
    print("\n=== CENARIO ZERO COST (1000s Limit) ===")
    inst_z = CInstance(10, 15, zero_cost=True)
    
    bd_z = BendersDecomposition(inst_z)
    ub_bz, lb_bz, gap_bz, time_bz = bd_z.solve(time_limit=1000)
    
    print(f"\nFinal Zero Cost:")
    print(f"UB: {ub_bz}")
    print(f"LB: {lb_bz}")
    print(f"Time: {time_bz}")

if __name__ == "__main__":
    run_experiment()