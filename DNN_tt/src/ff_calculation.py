from pathlib import Path
import logging
import random
from typing import Literal, Union

import matplotlib.pyplot as plt
import numpy as np
from tap import Tap
import torch as t
import yaml

from classes.NeuralNetworks import load_fold_combined_model
from classes.Loading import load_config, load_variables, load_data
from classes.FF_calculation import calculate_fake_factors_ungrouped, calculate_fake_factors_grouped
from classes.FF_calculation import calculate_fake_factors_incl_ungrouped, calculate_fake_factors_incl_grouped
from classes.FF_calculation import calculate_fake_factors_3split_ungrouped, calculate_fake_factor_frac_3split, calculate_fake_factors_grouped_3split
from classes.FF_calculation import calculate_fake_factor_classic, calculate_fake_factor_frac, calculate_fake_factor_classic_jvsg, apply_correction


SEED = 42
logger = logging.getLogger(__name__)


t.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
t.set_num_threads(8)

class Args(Tap):
    embedding: Literal["embedding", "no_embedding"] = "embedding"
    var = "variables"
    
    taus: Literal['split', 'incl', '3split'] = 'split' # split: calc 2 FF for tau1 and tau2 | incl: calc only 1 FF
    incl: Literal['and', 'or', 'andor'] = 'or' # Combine tau1 and tau2 AR with and or or
    frac: Literal['global', 'pt_binned', 'DNN'] = 'global' # global: use global fraction | pt_binned: use pt-binned fraction
    dnn_grouped: bool = True
    AR_comb: bool = False                                                              
    
    classic: bool = False
    correction: Literal['both', 'non_closure', 'drsr'] = 'non_closure'

args = Args().parse_args()

cfg_path = load_config('/work/tapp/TauFF/NF4FF/DNN_tt/configs/config_path.yaml')

DATA_PATH = f'{cfg_path["datasets"]}/{args.embedding}/combined_data_updated.feather'
DATA_CLASSIC_JV_PATH = "/work/tapp/TauFF/NF4FF/Data/datasets/classic/combined_data_jvoss.feather"
DATA_CLASSIC_SG_PATH = "/work/tapp/TauFF/NF4FF/Data/datasets/classic/combined_data_sgiappic.feather"

MASKS_PATH = cfg_path["masks"]
MASKS_PATH_INCL = [cfg_path["masks_incl_and"], cfg_path["masks_incl_or"], cfg_path["masks_incl_andor"]]
MASKS_PATH_3SPLIT = cfg_path["masks_3split"]

TRAINING_VAR_PATH = cfg_path["train_var"]
CHECKPOINT_DIR = cfg_path["training_results"]



def main():

    # ----- grouping definitions -----
    grouping_njets = (
        (0,),
        (1,),
        (2, 1000),
    )

    grouping_tdm = (
        (0,),
        (1,),
        (10,),
        (11,),
    )    
  
    training_variables = load_variables(TRAINING_VAR_PATH, args.var)
    training_variables_multiclass = load_variables(TRAINING_VAR_PATH, 'variables_for_multiclass')
    if args.taus == 'split':
        try:
            with open(cfg_path['fractions']+"/fractions.yaml", 'x') as file:
                dict_arlike = {'AR_like': {'ungrouped': '', 'njets': {}, 'tau_dm': {}}}
                dict_ar = {'AR': {'ungrouped': '', 'njets': {}, 'tau_dm': {}}}
                file.write('# saved values of fraction factors for ungrouped, njets and tauDM \n')
                yaml.safe_dump(dict_arlike, file)
                yaml.safe_dump(dict_ar, file)
            logger.info(f'Created {cfg_path["fractions"]}/fractions.yaml')
        except FileExistsError:
            logger.info(f'{cfg_path["fractions"]}/fractions.yaml already exists')

        try:
            with open(cfg_path['ff_normalization'], 'x') as file:
                dict_tau1 = {'tau1': {'tau_dm': {}, 'njets': {}}}
                dict_tau2 = {'tau2': {'tau_dm': {}, 'njets': {}}}
                file.write('# saved values of fraction factor normalization for njets and tauDM \n')
                yaml.safe_dump(dict_tau1, file)
                yaml.safe_dump(dict_tau2, file)
            logger.info(f'Created {cfg_path["ff_normalization"]}')
        except FileExistsError:
            logger.info(f'{cfg_path["ff_normalization"]} already exists')

    if args.taus == '3split':
        for name in ['tau1', 'tau2', 'tau1&2']:
            try:
                with open(cfg_path['fractions']+f"/fractions_{name}.yaml", 'x') as file:
                    dict_arlike = {'AR_like': {'ungrouped': '', 'njets': {}, 'tau_dm': {}}}
                    dict_ar = {'AR': {'ungrouped': '', 'njets': {}, 'tau_dm': {}}}
                    file.write('# saved values of fraction factors for ungrouped, njets and tauDM \n')
                    yaml.safe_dump(dict_arlike, file)
                    yaml.safe_dump(dict_ar, file)
                logger.info(f'Created {cfg_path["fractions"]}/fractions_{name}.yaml')
            except FileExistsError:
                logger.info(f'{cfg_path["fractions"]}/fractions_{name}.yaml already exists')

    # ----- calculate fake factors -----
    # classic: at the moment from jvoss smhtt ul v12

    if args.classic:
        df_classic = load_data(DATA_PATH, MASKS_PATH)
        #df_classic.drop(['ff_classic_tau1_nocorr', 'ff_classic_tau2_nocorr'], axis=1, inplace=True)
        #print(list(df_classic.columns))
        #exit()

        logger.info('Calculating classic FF...')
        calculate_fake_factor_classic(df_classic, correction=args.correction)

        logger.info(f"Saving classic dataframe with fake-factor columns to feather file: {DATA_PATH}")
        df_classic.to_feather(DATA_PATH)

        #df_classic_jv = load_data(DATA_CLASSIC_JV_PATH, MASKS_PATH)
        #df_classic_sg = load_data(DATA_CLASSIC_SG_PATH, MASKS_PATH)

        #logger.info('Calculating classic FF from jvoss...')
        #calculate_fake_factor_classic_jvsg(df_classic_jv, 'jv')
        #logger.info('Calculating classic FF from sgiappic...')
        #calculate_fake_factor_classic(df_classic_sg, 'sg')

        #logger.info(f"Saving classic dataframe with fake-factor columns to feather file: {DATA_CLASSIC_JV_PATH} and {DATA_CLASSIC_SG_PATH}")
        #df_classic_jv.to_feather(DATA_CLASSIC_JV_PATH)
        #df_classic_sg.to_feather(DATA_CLASSIC_SG_PATH)

        return None


    if args.taus=='split' and args.dnn_grouped:
        logger.info("Loading data...")
        df = load_data(DATA_PATH, MASKS_PATH)

        for group_var, group_def, name, long_name in zip([['tau_decaymode_1', 'tau_decaymode_2'], 'njets'], [grouping_tdm, grouping_njets], ['tau_dm', 'njets'], ['tau_decaymode', 'njets']):

            logger.info(f"Loading model for {long_name}...")
            model1 = load_fold_combined_model(
                        even_model_path=Path(CHECKPOINT_DIR) / f'{long_name}' / '2split'/ 'tau1' / 'fold_even',
                        odd_model_path=Path(CHECKPOINT_DIR) / f'{long_name}' / '2split' / 'tau1' / 'fold_odd',
                    )
            model2 = load_fold_combined_model(
                even_model_path=Path(CHECKPOINT_DIR) / f'{long_name}' / '2split' / 'tau2' / 'fold_even',
                odd_model_path=Path(CHECKPOINT_DIR) / f'{long_name}' / '2split' / 'tau2' / 'fold_odd',
            )


            logger.info(f"Calculating fake factors for {name} with grouping variable {group_var} and grouping definition {group_def}...")
            calculate_fake_factors_grouped(
                df=df,
                model_tau1=model1,
                model_tau2=model2,
                training_variables=training_variables,
                grouping_variable = group_var,
                grouping_definition = group_def,
                output_suffix = name,
                AR_comb=args.AR_comb,
                normalization_file = cfg_path['ff_normalization'],
            )

            # ----- calculate fake factors in DR -----
            logger.info("Calculating fake factors in DR...")
            calculate_fake_factors_grouped(
                df=df,
                model_tau1=model1,
                model_tau2=model2,
                training_variables=training_variables,
                DR = True,
                grouping_variable = group_var,
                grouping_definition = group_def,
                output_suffix = name,
            )

            
            if args.AR_comb:
                ar = df.AR_comb
                ar1, ar2 = ar, ar
            else:
                ar1, ar2 = df.AR_tau1, df.AR_tau2

            if args.frac == 'global':
                logger.info("Applying fake factor corrections...")
                apply_correction(
                    df=df,
                    df1=ar1,
                    df2=ar2,
                    grouping=name,
                    correction=args.correction,
                )

            logger.info("Applying fake factor fractions...")
            calculate_fake_factor_frac(
                df=df,
                df1=ar1,
                df2=ar2,
                frac_file=cfg_path['fractions']+'/fractions.yaml',
                grouping=name,
                grouping_variable = group_var,
                grouping_definition = group_def,
                fraction=args.frac,
                training_variables=training_variables_multiclass,
                train_frac=True,
            )

    elif args.taus == 'split' and not args.dnn_grouped:
        logger.info("Loading data...")
        df = load_data(DATA_PATH, MASKS_PATH)

        logger.info(f"Loading model for ungrouped...")
        model1 = load_fold_combined_model(
                    even_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '2split'/ 'tau1' / 'fold_even',
                    odd_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '2split' / 'tau1' / 'fold_odd',
                )
        model2 = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '2split' / 'tau2' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '2split' / 'tau2' / 'fold_odd',
        )
        
        logger.info("Calculating fake factors...")
        calculate_fake_factors_ungrouped(
            df=df,
            model_tau1=model1,
            model_tau2=model2,
            training_variables=training_variables,
            AR_comb=args.AR_comb,
        )

        logger.info("Calculating fake factors in DR...")
        calculate_fake_factors_ungrouped(
            df=df,
            model_tau1=model1,
            model_tau2=model2,
            training_variables=training_variables,
            DR = True,
        )

        logger.info(f"Applying fake factor {args.frac} fractions...")
        if args.AR_comb:
            ar = df.AR_comb
            ar1, ar2 = ar, ar
        else:
            ar1, ar2 = df.AR_tau1, df.AR_tau2
        calculate_fake_factor_frac(
            df=df,
            df1=ar1,
            df2=ar2,
            frac_file=cfg_path['fractions']+"/fractions.yaml",
            fraction=args.frac,
            training_variables=training_variables_multiclass,
            train_frac=True,
        )       
            

    elif args.taus == 'incl' and args.dnn_grouped:
        if args.incl=='and': incl = 0
        elif args.incl=='or': incl = 1
        elif args.incl=='andor': incl = 2
        else:
            logger.error(f'Value Error: args.incl = {args.incl}, but only accepts "and or "or".')
            exit() 

        logger.info("Loading model for inclusive split in njets...")
        model = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / 'njets' / f'tau_incl_{args.incl}' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / 'njets' / f'tau_incl_{args.incl}' / 'fold_odd',
        )

        logger.info("Loading data...")
        df = load_data(DATA_PATH, MASKS_PATH_INCL[incl])
        
        logger.info("Calculating fake factors inclusive...")
        calculate_fake_factors_incl_grouped(
            df=df,
            incl = args.incl,
            model=model,
            training_variables=training_variables,
            grouping_variable = 'njets',
            grouping_definition = grouping_njets,
            output_suffix = 'njets',
        )

        # ----- calculate fake factors in DR -----
        logger.info("Calculating incusive fake factors in DR...")
        calculate_fake_factors_incl_grouped(
            df=df,
            incl=args.incl,
            model=model,
            training_variables=training_variables,
            DR = True,
            grouping_variable = 'njets',
            grouping_definition = grouping_njets,
            output_suffix = 'njets',
        )

    elif args.taus == 'incl' and not args.dnn_grouped:
        if args.incl=='and': incl = 0
        elif args.incl=='or': incl = 1
        elif args.incl=='andor': incl = 2
        else:
            logger.error(f'Value Error: args.incl = {args.incl}, but only accepts "and or "or".')
            exit()

        logger.info("Loading data...")
        df = load_data(DATA_PATH, MASKS_PATH_INCL[incl])

        logger.info("Loading model for inclusive grouped...")
        model = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / 'ungrouped' / f'tau_incl_{args.incl}' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / 'ungrouped' / f'tau_incl_{args.incl}' / 'fold_odd',
        )

        
        logger.info("Calculating fake factors inclusive...")
        calculate_fake_factors_incl_ungrouped(
            df=df,
            incl = args.incl,
            model=model,
            training_variables=training_variables,
        )

        # ----- calculate fake factors in DR -----
        logger.info("Calculating incusive fake factors in DR...")
        calculate_fake_factors_incl_ungrouped(
            df=df,
            incl=args.incl,
            model=model,
            training_variables=training_variables,
            DR = True
        )

    elif args.taus == '3split' and not args.dnn_grouped:
        logger.info("Loading data...")
        df = load_data(DATA_PATH, MASKS_PATH_3SPLIT)

        logger.info(f"Loading model for ungrouped 3 way split...")
        model1 = load_fold_combined_model(
                    even_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '3split'/ 'tau1' / 'fold_even',
                    odd_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '3split' / 'tau1' / 'fold_odd',
                )
        model2 = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '3split' / 'tau2' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '3split' / 'tau2' / 'fold_odd',
        )
        model3 = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '3split' / 'tau1&2' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / f'ungrouped' / '3split' / 'tau1&2' / 'fold_odd',
        )

        logger.info("Calculating fake factors...")
        calculate_fake_factors_3split_ungrouped(
            df=df,
            model1=model1,
            model2=model2,
            model3=model3,
            training_variables=training_variables,
            AR_comb=args.AR_comb,
        )

        logger.info("Calculating fake factors in DR...")
        calculate_fake_factors_3split_ungrouped(
            df=df,
            model1=model1,
            model2=model2,
            model3=model3,
            training_variables=training_variables,
            DR = True,
            AR_comb=args.AR_comb,
        )

        logger.info(f"Applying fake factor {args.frac} fractions...")
        calculate_fake_factor_frac_3split(
            df=df,
            frac_file=cfg_path['fractions'],
            fraction=args.frac,
            where_calc_frac = 'AR_like',
            training_variables=training_variables_multiclass,
            train_frac=True,
            AR_comb=args.AR_comb,
        )       

    elif args.taus=='3split' and args.dnn_grouped:
        logger.info("Loading data...")
        df = load_data(DATA_PATH, MASKS_PATH_3SPLIT)

        logger.info(f"Loading model for njets...")
        model1 = load_fold_combined_model(
                    even_model_path=Path(CHECKPOINT_DIR) / f'njets' / '3split'/ 'tau1' / 'fold_even',
                    odd_model_path=Path(CHECKPOINT_DIR) / f'njets' / '3split' / 'tau1' / 'fold_odd',
                )
        model2 = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / f'njets' / '3split' / 'tau2' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / f'njets' / '3split' / 'tau2' / 'fold_odd',
        )
        model3 = load_fold_combined_model(
            even_model_path=Path(CHECKPOINT_DIR) / f'njets' / '3split' / 'tau1&2' / 'fold_even',
            odd_model_path=Path(CHECKPOINT_DIR) / f'njets' / '3split' / 'tau1&2' / 'fold_odd',
        )


        logger.info(f"Calculating fake factors for njets and grouping definition {grouping_njets}...")
        calculate_fake_factors_grouped_3split(
            df=df,
            model1=model1,
            model2=model2,
            model3=model3,
            training_variables=training_variables,
            grouping_variable = 'njets',
            grouping_definition = grouping_njets,
            output_suffix = 'njets',
            AR_comb=args.AR_comb,
        )

        # ----- calculate fake factors in DR -----
        logger.info("Calculating fake factors in DR...")
        calculate_fake_factors_grouped_3split(
            df=df,
            model1=model1,
            model2=model2,
            model3=model3,
            training_variables=training_variables,
            DR = True,
            grouping_variable = 'njets',
            grouping_definition = grouping_njets,
            output_suffix = 'njets',
            AR_comb=args.AR_comb,
        )

        logger.info("Applying fake factor fractions...")
        calculate_fake_factor_frac_3split(
            df=df,
            frac_file=cfg_path['fractions'],
            grouping='njets',
            grouping_variable = 'njets',
            grouping_definition = grouping_njets,
            fraction=args.frac,
            where_calc_frac = 'AR_like',
            training_variables=training_variables_multiclass,
            train_frac=True,
            AR_comb=args.AR_comb,
        )

    if args.taus == 'split' or args.taus == '3split':
        logger.info(f"Saving main dataframe to feather file: {DATA_PATH}")
        df.to_feather(DATA_PATH)
    elif args.taus == 'incl':
        logger.info(f"Saving tau inclusive dataframe to feather file: {DATA_PATH}")
        df.to_feather(DATA_PATH)
    else:
        logger.warning(f'df could not be saved. taus = {args.taus}, but accepts only "split", "3split", and "incl"')


if __name__ == '__main__':
    main()
    logger.info("Done.")
