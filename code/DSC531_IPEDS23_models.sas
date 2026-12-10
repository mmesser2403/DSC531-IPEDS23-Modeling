libname IPEDS23 '~/IPEDS23';
options fmtsearch=(IPEDS23);

proc python;
submit;
import importlib
missing = [p for p in ['pandas', 'numpy', 'sklearn', 'xgboost', 'matplotlib']
           if importlib.util.find_spec(p) is None]
print('MISSING PYTHON PACKAGES:', missing if missing else 'none, all good')
endsubmit;
run;

proc python;
submit;
# Setup

import os, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold,
                                     GridSearchCV, RandomizedSearchCV)
from sklearn.linear_model import LassoCV, Lasso, LogisticRegressionCV
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, roc_auc_score,
                             accuracy_score, balanced_accuracy_score, confusion_matrix, log_loss)
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)

def show():
    SAS.pyplot(plt)
    plt.close('all')

SEED = 42

def xgb_shap(model, Xt):
    contrib = model.get_booster().predict(xgboost.DMatrix(Xt), pred_contribs=True)
    return contrib[:, :-1]

def shap_plot(sv, Xt, max_display, title):
    order = np.argsort(np.abs(sv).mean(0))[::-1][:max_display]
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(9, 0.45 * max_display + 1.5))
    for row, j in enumerate(order[::-1]):
        x = Xt.iloc[:, j]
        col = x.rank(pct=True)
        y = row + rng.uniform(-0.3, 0.3, len(x))
        miss = x.isna().values
        ax.scatter(sv[miss, j], y[miss], c='lightgray', s=8)
        sc = ax.scatter(sv[~miss, j], y[~miss], c=col[~miss], cmap='coolwarm', s=8, vmin=0, vmax=1)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(Xt.columns[order[::-1]])
    ax.axvline(0, c='gray', lw=0.8)
    ax.set_xlabel('SHAP value (push on prediction)'); ax.set_title(title)
    cb = fig.colorbar(sc, ax=ax); cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High']); cb.set_label('Feature value')
    plt.tight_layout(); show()

# Load and merge data
try:
    DATA_DIR = SAS.sasfnc('pathname', 'IPEDS23')
except Exception:
    DATA_DIR = ''
if not DATA_DIR or not os.path.isdir(DATA_DIR):
    DATA_DIR = os.path.expanduser('~/IPEDS23')
print('Reading IPEDS23 from', DATA_DIR)

def rd(name):
    df = pd.read_sas(os.path.join(DATA_DIR, name + '.sas7bdat'), encoding='latin1')
    df.columns = [c.upper() for c in df.columns]
    return df

base = rd('hd23')
tables = {
    'adm23': rd('adm23'), 'drvadm23': rd('drvadm23'), 'degratio23': rd('degratio23'),
    'drvhr23': rd('drvhr23'), 'ef23d': rd('ef23d'), 'financial': rd('financial'),
    'grads23': rd('grads23'), 'headcount23': rd('headcount23'), 'ic2023': rd('ic2023'),
    'pell23': rd('pell23').groupby('UNITID', as_index=False).PELLRATIO.mean(),
    'sfa23p': rd('sfa23p'), 'ipeds22data': rd('ipeds22data'),
}
source = {c: 'hd23' for c in base.columns}
ipeds = base
for name, df in tables.items():
    df = df.drop(columns=[c for c in df.columns if c != 'UNITID' and c in ipeds.columns])
    for c in df.columns:
        source.setdefault(c, name)
    ipeds = ipeds.merge(df, on='UNITID', how='left')

print(ipeds.shape)
print(ipeds.CONTROL.value_counts().rename({1: 'Public', 2: 'Private nonprofit'}))
print('Schools with GBA6RTT:', ipeds.GBA6RTT.notna().sum())

# Variable roles and leakage

ID     = ['UNITID', 'INSTNM', 'CITY', 'ZIP', 'STATE']
TEXT   = ['PUBLICPRIVATE', 'HIGHESTOFFER', 'BASICCARNEGIE', 'ENROLLCARNEGIE', 'BEAREGION', 'REGION']
REDUND = ['FIPS', 'CONFNO1', 'CONFNO2', 'CONFNO3', 'CONFNO4']
SPLIT  = ['ADMSSNM','ADMSSNW','APPLCNM','APPLCNW','ENRLM','ENRLW','ENRLFTM','ENRLFTW','ENRLPTM','ENRLPTW',
          'DVADM02','DVADM03','DVADM05','DVADM06','DVADM08','DVADM09','DVADM11','DVADM12','EFYTOTLM','EFYTOTLW']
LEAK_GRAD = ['GBA6RTT', 'GBA6RTM', 'GBA6RTW', 'GRRTTOT', 'GRRTM', 'GRRTW', 'PGGRRTT']
LEAK_CTRL = ['CONTROL', 'PUBLICPRIVATE', 'CNTLAFFI', 'PUBPRIME', 'PUBSECON', 'RELAFFIL',
             'TUITVARY', 'TUITVRY1', 'TUITVRY2', 'TUITVRY3']
IC_NUMERIC = ['ROOMCAP', 'MEALSWK', 'ROOMAMT', 'BOARDAMT', 'RMBRDAMT', 'APPLFEEU', 'APPLFEEG', 'DISABPCT']

def candidate_vars(exclude):
    drop = set(ID + TEXT + REDUND + SPLIT + exclude)
    cols = [c for c in ipeds.columns if c not in drop and ipeds[c].nunique(dropna=False) > 1]
    nom = [c for c in cols if (source[c] in ('hd23', 'ic2023') and c not in IC_NUMERIC)
           or c.startswith('ADMCON') or c == 'OBEREG']
    cont = [c for c in cols if c not in nom]
    return nom, cont

# Quick leakage screen

y_pub = (ipeds.CONTROL == 1).astype(int)
from sklearn.model_selection import cross_val_score
screen = []
for c in [c for c in ipeds.columns if c not in ID + ['CONTROL']]:
    x = ipeds[c]
    if not pd.api.types.is_numeric_dtype(x):
        x = x.astype('category').cat.codes.astype(float)
    auc = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=SEED),
                          x.fillna(-999).to_frame(), y_pub, cv=5, scoring='roc_auc').mean()
    screen.append((c, source[c], round(auc, 3)))
screen = pd.DataFrame(screen, columns=['variable', 'table', 'single_var_auc']).sort_values('single_var_auc', ascending=False)
print(screen.head(12))

# Shared preprocessing

def slog(x): return np.sign(x) * np.log1p(np.abs(x))

def onehot():
    return Pipeline([('imp', SimpleImputer(strategy='constant', fill_value=-9)),
                     ('oh', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=10, sparse_output=False))])

def linear_pre(nom, cont, Xtr):
    skew = Xtr[cont].skew().abs()
    logc = [c for c in cont if skew[c] > 2]
    lin  = [c for c in cont if c not in logc]
    return ColumnTransformer([
        ('nom', onehot(), nom),
        ('log', Pipeline([('log', FunctionTransformer(slog, feature_names_out='one-to-one')),
                          ('imp', SimpleImputer(strategy='median', add_indicator=True)),
                          ('sc', StandardScaler())]), logc),
        ('lin', Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),
                          ('sc', StandardScaler())]), lin)], verbose_feature_names_out=False)

def tree_pre(nom, cont):
    return ColumnTransformer([('nom', onehot(), nom), ('num', 'passthrough', cont)],
                             verbose_feature_names_out=False)

def base_var(feature, originals):
    f = feature.replace('missingindicator_', '')
    for o in sorted(originals, key=len, reverse=True):
        if f == o or f.startswith(o + '_'):
            return o
    return f

# Part 1: Graduation rate (GBA6RTT)

d1 = ipeds[ipeds.GBA6RTT.notna()].reset_index(drop=True)
nom1, cont1 = candidate_vars(LEAK_GRAD)
X1, y1 = d1[nom1 + cont1], d1.GBA6RTT
X1tr, X1te, y1tr, y1te = train_test_split(X1, y1, test_size=0.3, random_state=SEED)
cv1 = KFold(5, shuffle=True, random_state=SEED)
print(f'{len(nom1)} nominal + {len(cont1)} continuous candidates; train {len(X1tr)}, test {len(X1te)}')
print(y1.describe().round(1))

res1, mods1 = {}, {}
def eval_reg(name, est, cv_rmse):
    p_tr, p_te = est.predict(X1tr), est.predict(X1te)
    res1[name] = {'CV RMSE': cv_rmse, 'Test RMSE': mean_squared_error(y1te, p_te) ** .5,
                  'Test MAE': mean_absolute_error(y1te, p_te), 'Train R2': r2_score(y1tr, p_tr),
                  'Test R2': r2_score(y1te, p_te)}
    res1[name]['R2 gap'] = res1[name]['Train R2'] - res1[name]['Test R2']
    mods1[name] = est
    return pd.Series(res1[name]).round(3)

# LASSO linear regression

pre_l1 = linear_pre(nom1, cont1, X1tr)
lcv = Pipeline([('pre', pre_l1), ('m', LassoCV(cv=cv1, alphas=60, max_iter=20000, random_state=SEED))]).fit(X1tr, y1tr)
mse = lcv[-1].mse_path_.mean(1); se = lcv[-1].mse_path_.std(1) / np.sqrt(cv1.n_splits)
i_min = mse.argmin()
alpha_1se = lcv[-1].alphas_[(mse <= mse[i_min] + se[i_min])].max()
lasso = Pipeline([('pre', linear_pre(nom1, cont1, X1tr)), ('m', Lasso(alpha=alpha_1se, max_iter=20000))]).fit(X1tr, y1tr)
cv_rmse = np.sqrt(mse[lcv[-1].alphas_ == alpha_1se][0])
print(f'alpha (min CV) = {lcv[-1].alpha_:.3f}, alpha (1-SE) = {alpha_1se:.3f}')
print('non-zero coefficients:', (lasso[-1].coef_ != 0).sum(), 'of', len(lasso[-1].coef_))
print(eval_reg('LASSO', lasso, cv_rmse))

# Regression tree

tree1 = GridSearchCV(Pipeline([('pre', tree_pre(nom1, cont1)), ('m', DecisionTreeRegressor(random_state=SEED))]),
                     {'m__max_depth': [3, 4, 5, 6, 8], 'm__min_samples_leaf': [10, 20, 40]},
                     cv=cv1, scoring='neg_root_mean_squared_error').fit(X1tr, y1tr)
print(tree1.best_params_)
print(eval_reg('Regression tree', tree1.best_estimator_, -tree1.best_score_))

t = tree1.best_estimator_
plt.figure(figsize=(20, 8))
plot_tree(t[-1], feature_names=list(t[0].get_feature_names_out()), max_depth=2, filled=True,
          impurity=False, fontsize=9, precision=1)
plt.title('Regression tree, top 3 levels'); show()

# Random forest

rf1 = RandomizedSearchCV(Pipeline([('pre', tree_pre(nom1, cont1)),
                                   ('m', RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1))]),
                         {'m__max_features': [0.1, 0.2, 0.33, 0.5], 'm__min_samples_leaf': [1, 3, 5, 10],
                          'm__max_depth': [None, 10, 20]},
                         n_iter=12, cv=cv1, scoring='neg_root_mean_squared_error', random_state=SEED).fit(X1tr, y1tr)
print(rf1.best_params_)
print(eval_reg('Random forest', rf1.best_estimator_, -rf1.best_score_))

# XGBoost

xgb1 = RandomizedSearchCV(Pipeline([('pre', tree_pre(nom1, cont1)),
                                    ('m', XGBRegressor(random_state=SEED, n_jobs=-1, tree_method='hist'))]),
                          {'m__n_estimators': [300, 500, 800], 'm__learning_rate': [0.02, 0.05],
                           'm__max_depth': [2, 3, 4], 'm__subsample': [0.7, 0.85],
                           'm__colsample_bytree': [0.3, 0.5], 'm__min_child_weight': [10, 20, 40],
                           'm__reg_lambda': [5, 10, 20], 'm__reg_alpha': [1, 5, 10]},
                          n_iter=25, cv=cv1, scoring='neg_root_mean_squared_error', random_state=SEED).fit(X1tr, y1tr)
print(xgb1.best_params_)
print(eval_reg('XGBoost', xgb1.best_estimator_, -xgb1.best_score_))

# Performance comparison

baseline = mean_squared_error(y1te, np.full(len(y1te), y1tr.mean())) ** .5
perf1 = pd.DataFrame(res1).T.round(3)
print(f'Baseline (predict the training mean): test RMSE = {baseline:.2f}')
print(perf1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
perf1[['CV RMSE', 'Test RMSE', 'Test MAE']].plot.bar(ax=ax[0], rot=0, title='Error (percentage points, lower is better)')
ax[0].axhline(baseline, ls='--', c='gray', label='mean-only baseline'); ax[0].legend()
perf1[['Train R2', 'Test R2']].plot.bar(ax=ax[1], rot=0, title='R²: train vs test')
plt.tight_layout(); show()

# Important variables

imp1 = {}
for name, est in mods1.items():
    pi = permutation_importance(est, X1te, y1te, n_repeats=5, random_state=SEED,
                                scoring='neg_root_mean_squared_error', n_jobs=-1)
    imp1[name] = pd.Series(pi.importances_mean, index=X1te.columns)
imp1 = pd.DataFrame(imp1)
imp1['mean rank'] = imp1.rank(ascending=False).mean(axis=1)
imp1['table'] = [source[c] for c in imp1.index]
top1 = imp1.sort_values('mean rank').head(15)
print(top1.round(2))

top1.drop(columns=['mean rank', 'table']).iloc[::-1].plot.barh(figsize=(9, 7))
plt.xlabel('Increase in test RMSE when shuffled (points)'); plt.title('Permutation importance, top 15 by average rank')
plt.tight_layout(); show()

# Direction of effects

names = lasso[0].get_feature_names_out()
coef1 = pd.Series(lasso[-1].coef_, index=names)
coef1 = coef1[coef1 != 0].sort_values(key=abs, ascending=False)
print(coef1.head(25).round(2).to_frame('coef (pts per SD)'))

xg = xgb1.best_estimator_
Xt = pd.DataFrame(xg[0].transform(X1te), columns=xg[0].get_feature_names_out())
sv = xgb_shap(xg[-1], Xt)
shap_plot(sv, Xt, 15, 'XGBoost SHAP, graduation rate')

# Part 2: Public vs. Private control

nom2, cont2 = candidate_vars(LEAK_CTRL)
X2, y2 = ipeds[nom2 + cont2], (ipeds.CONTROL == 1).astype(int)
X2tr, X2te, y2tr, y2te = train_test_split(X2, y2, test_size=0.3, random_state=SEED, stratify=y2)
cv2 = StratifiedKFold(5, shuffle=True, random_state=SEED)
print(f'{len(nom2)} nominal + {len(cont2)} continuous candidates; train {len(X2tr)}, test {len(X2te)}')

res2, mods2 = {}, {}
def eval_clf(name, est, cv_auc, Xte=None, yte=None, Xtr=None, ytr=None, store=None):
    Xte = X2te if Xte is None else Xte; yte = y2te if yte is None else yte
    Xtr = X2tr if Xtr is None else Xtr; ytr = y2tr if ytr is None else ytr
    store = res2 if store is None else store
    p, ptr = est.predict_proba(Xte)[:, 1], est.predict_proba(Xtr)[:, 1]
    tn, fp, fn, tp = confusion_matrix(yte, p > .5).ravel()
    store[name] = {'CV AUC': cv_auc, 'Train AUC': roc_auc_score(ytr, ptr), 'Test AUC': roc_auc_score(yte, p),
                   'Accuracy': accuracy_score(yte, p > .5), 'Balanced acc': balanced_accuracy_score(yte, p > .5),
                   'Sensitivity (public)': tp / (tp + fn), 'Specificity (private)': tn / (tn + fp),
                   'Log loss': log_loss(yte, p)}
    if store is res2: mods2[name] = est
    return pd.Series(store[name]).round(3)

# Part 2 models

logit = Pipeline([('pre', linear_pre(nom2, cont2, X2tr)),
                  ('m', LogisticRegressionCV(Cs=15, cv=cv2, l1_ratios=(1,), solver='liblinear',
                                             scoring='roc_auc', max_iter=2000, random_state=SEED))]).fit(X2tr, y2tr)
print('non-zero coefficients:', (logit[-1].coef_ != 0).sum())
print(eval_clf('L1 logistic', logit, logit[-1].scores_[1].mean(0).max()))

tree2 = GridSearchCV(Pipeline([('pre', tree_pre(nom2, cont2)), ('m', DecisionTreeClassifier(random_state=SEED))]),
                     {'m__max_depth': [2, 3, 4, 5, 6], 'm__min_samples_leaf': [10, 20, 40]},
                     cv=cv2, scoring='roc_auc').fit(X2tr, y2tr)
print(tree2.best_params_)
print(eval_clf('Classification tree', tree2.best_estimator_, tree2.best_score_))

rf2 = RandomizedSearchCV(Pipeline([('pre', tree_pre(nom2, cont2)),
                                   ('m', RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1))]),
                         {'m__max_features': [0.05, 0.1, 0.2, 0.33], 'm__min_samples_leaf': [1, 3, 5, 10]},
                         n_iter=10, cv=cv2, scoring='roc_auc', random_state=SEED).fit(X2tr, y2tr)
print(rf2.best_params_)
print(eval_clf('Random forest', rf2.best_estimator_, rf2.best_score_))

xgb_space = {'m__n_estimators': [200, 400, 600], 'm__learning_rate': [0.02, 0.05, 0.1], 'm__max_depth': [2, 3, 4],
             'm__subsample': [0.7, 0.85], 'm__colsample_bytree': [0.3, 0.5], 'm__min_child_weight': [5, 10, 20],
             'm__reg_lambda': [5, 10, 20], 'm__reg_alpha': [0, 1, 5]}
xgb2 = RandomizedSearchCV(Pipeline([('pre', tree_pre(nom2, cont2)),
                                    ('m', XGBClassifier(random_state=SEED, n_jobs=1, eval_metric='logloss'))]),
                          xgb_space, n_iter=20, cv=cv2, scoring='roc_auc', random_state=SEED, n_jobs=-1).fit(X2tr, y2tr)
print(xgb2.best_params_)
print(eval_clf('XGBoost', xgb2.best_estimator_, xgb2.best_score_))

# Performance comparison

perf2 = pd.DataFrame(res2).T.round(3)
print(perf2)

# Important variables and direction

imp2 = {}
for name, est in mods2.items():
    pi = permutation_importance(est, X2te, y2te, n_repeats=5, random_state=SEED, scoring='roc_auc', n_jobs=-1)
    imp2[name] = pd.Series(pi.importances_mean, index=X2te.columns)
imp2 = pd.DataFrame(imp2)
imp2['mean rank'] = imp2.rank(ascending=False).mean(axis=1)
imp2['table'] = [source[c] for c in imp2.index]
print(imp2.sort_values('mean rank').head(12).round(4))

coef2 = pd.Series(logit[-1].coef_[0], index=logit[0].get_feature_names_out())
coef2 = coef2[coef2 != 0].sort_values(key=abs, ascending=False)
out = coef2.head(15).to_frame('log-odds per SD')
out['odds ratio'] = np.exp(out['log-odds per SD'])
print(out.round(2))

t2 = tree2.best_estimator_
print(export_text(t2[-1], feature_names=list(t2[0].get_feature_names_out()), max_depth=3))

xg2 = xgb2.best_estimator_
Xt2 = pd.DataFrame(xg2[0].transform(X2te), columns=xg2[0].get_feature_names_out())
sv2 = xgb_shap(xg2[-1], Xt2)
shap_plot(sv2, Xt2, 12, 'XGBoost SHAP, log-odds of public')

# Sensitivity check: no financial variables

MONEY = [c for c in ipeds.columns if source[c] == 'financial'] + ['TUITFEES22_23', 'UAGRNTA']
nom3, cont3 = candidate_vars(LEAK_CTRL + MONEY)
X3tr, X3te = X2tr[nom3 + cont3], X2te[nom3 + cont3]
res3 = {}
lg3 = Pipeline([('pre', linear_pre(nom3, cont3, X3tr)),
                ('m', LogisticRegressionCV(Cs=15, cv=cv2, l1_ratios=(1,), solver='liblinear',
                                           scoring='roc_auc', max_iter=2000, random_state=SEED))]).fit(X3tr, y2tr)
eval_clf('L1 logistic (no money)', lg3, lg3[-1].scores_[1].mean(0).max(), X3te, y2te, X3tr, y2tr, res3)
tr3 = GridSearchCV(Pipeline([('pre', tree_pre(nom3, cont3)), ('m', DecisionTreeClassifier(random_state=SEED))]),
                   {'m__max_depth': [2, 3, 4, 5, 6], 'm__min_samples_leaf': [10, 20, 40]},
                   cv=cv2, scoring='roc_auc').fit(X3tr, y2tr)
eval_clf('Tree (no money)', tr3.best_estimator_, tr3.best_score_, X3te, y2te, X3tr, y2tr, res3)
xg3 = RandomizedSearchCV(Pipeline([('pre', tree_pre(nom3, cont3)),
                                   ('m', XGBClassifier(random_state=SEED, n_jobs=1, eval_metric='logloss'))]),
                         xgb_space, n_iter=20, cv=cv2, scoring='roc_auc', random_state=SEED, n_jobs=-1).fit(X3tr, y2tr)
eval_clf('XGBoost (no money)', xg3.best_estimator_, xg3.best_score_, X3te, y2te, X3tr, y2tr, res3)
print(pd.DataFrame(res3).T.round(3))

pi3 = permutation_importance(xg3.best_estimator_, X3te, y2te, n_repeats=5, random_state=SEED, scoring='roc_auc', n_jobs=-1)
print(pd.Series(pi3.importances_mean, index=X3te.columns).sort_values(ascending=False).head(10).round(4).to_frame('XGB (no money) importance'))
endsubmit;
run;
