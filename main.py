from utils import my_data_acqusition as dtac
from utils import my_data_processing as dtpr
from utils import my_data_representing as dtre
from utils import my_model_train as mdtr
from utils import my_base_func as dtba

import torch
import torch.nn as nn
import numpy as np

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Set random seed for full reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # for GPU
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # make cudnn deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    regenarate = True
    
    
    
    TASK_TYPE = "regression"     
    #TASK_TYPE = "classification"
    
    RETRAIN = 1
    
    
    THETA = 0.025
    ############# acquire the necessary data ###################

    if (not os.path.exists("data_fetched/data_raw.db") or regenarate):

        START_DATE = "2015-01-01"
        END_DATE = "2025-12-31"
        
        data_id = [
            # =====================
            # Equity markets
            # =====================
            "SP500",
            "DJIA",
            "NASDAQCOM",

            # =====================
            # Volatility & risk
            # =====================
            "VIXCLS",
            "TEDRATE",
            "STLFSI4",

            # =====================
            # Credit spreads
            # =====================
            "BAMLH0A0HYM2",
            "BAMLC0A0CM",
            "BAMLC0A1CAAA",
            "BAMLC0A4CBBB",

            # =====================
            # Interest rates
            # =====================
            "GS3M",
            "GS2",
            "GS10",
            "GS30",
            "T10Y2Y",
            "T10Y3M",

            # =====================
            # Inflation
            # =====================
            "CPIAUCSL",
            "CPILFESL",
            "PCEPI",

            # =====================
            # Liquidity
            # =====================
            "M2SL",
            "WALCL",

            # =====================
            # Labor market
            # =====================
            "UNRATE",
            "PAYEMS",

            # =====================
            # Economic activity
            # =====================
            "INDPRO",
            "TCU",
            "DGORDER",

            # =====================
            # Housing
            # =====================
            "CSUSHPISA",
            "HOUST",
            "PERMIT",

            # =====================
            # Consumption & sentiment
            # =====================
            "UMCSENT",
            "RSAFS"
        ]




        data_id = dtac.FilterExistingSeriesIds(data_id,"data_raw.db")

        dataframes = dtac.FetchFredSeriesList(
            series_ids=data_id,
            start_date=START_DATE,
            end_date=END_DATE,
            api_key=MY_KEY
        )
        
        
        # store the data in SQlite
        dtac.StoreDataframesToSqlite(dtac.CreateDictName(dataframes),"data_raw.db")

        dict_df_raw = dtpr.LoadSqliteTablesAsDataframes("data_raw.db")
        

    ################## format, project and clean the data #####################
    
    if (not os.path.exists("data_fetched/data_processed.db") or regenarate):
        
        dict_df_raw = dtpr.LoadSqliteTablesAsDataframes("data_raw.db")
        
        dict_df_retype = dtpr.CleanAndRekeyDataframes(dict_df_raw)
        
        for k,df in dict_df_retype.items():
            print(k + str(df.shape))
                
        # merge all series into one dataframe
        df_processing = dtpr.MergeSeriesDataframes(dict_df_retype)

        # forward fill missing values caused by different data frequencies
        df_processing = dtpr.ForwardFillMergedDataframe(df_processing)

        # compute log returns for price series
        price_cols = ["SP500", "DJIA", "NASDAQCOM"]
        df_processing = dtpr.AddLogReturnForColumns(df_processing, price_cols)

        # remove initial rows with unavoidable NaNs
        df_processing = df_processing.iloc[2:].reset_index(drop=True)

        # remove abnormal rows (NaN / inf)
        df_processing = dtpr.DropAbnormalRows(df_processing)


        # build other static datas based on the original data
        feature_cols = [c for c in df_processing.columns if c not in ["date"]]

        df_processing = dtpr.BuildStateDataset(
            df_processing,
            feature_cols=feature_cols,
            target_col="SP500_logret",
            rolling_mean_cols = ["SP500","SP500_logret"],
            lookback=30,
            horizon=20,
            task=TASK_TYPE,
            theta = THETA
        )

        # remove abnormal samples after window construction
        df_processing = dtpr.DropAbnormalRows(df_processing)

        # split dataset into train / val / test by time
        dict_df_processed = dtpr.SplitDatasetByTime(df_processing)

        # apply Gaussian (z-score) normalization
        dict_df_processed = dtpr.GaussianNormalizeByTarget(dict_df_processed,"train",["date", "target"])
        
        dict_df_processed = dtac.SanitizeColumnNamesDict(dict_df_processed)

        
        dtac.StoreDataframesToSqlite(dict_df_processed,"data_processed.db","replace")

    ################### perform exploratory data analysis################
    ISPICK = True
    PCA_RANGE = 0.1
    PCA_PICK = 10
    
    exclude_col = ["date","target"]
    
    dict_df_representing = dtpr.LoadSqliteTablesAsDataframes("data_processed.db")
    
    
    df_train = dict_df_representing["train"]
    
    evalue, evector = (dtre.ComputePCAFromDataframe(df_train,exclude_col))
    
    num = ((evalue>PCA_RANGE).sum())
    
    for k,df in dict_df_representing.items():
        
        dict_df_representing[k] = dtre.ProjectDataframeByEigenvectors(df,exclude_col,evector[0:num])
        
    
    print(len(evalue[evalue>PCA_RANGE]))
    
    x_cols = []
    if ISPICK:
        for i in range(PCA_PICK):
            x_col = "pca_" + str(i+1)
            x_cols.append(x_col)

    else:
        for i in range(len(evalue[evalue>PCA_RANGE])):
            x_col = "pca_" + str(i+1)
            x_cols.append(x_col)
        
    
    dtba.PlotPCAFeaturesVsTarget(dict_df_representing["train"],x_cols,"target","img.png")
    
    
    # dict_df_representing = dtre.BuildSlidingWindowDict(dict_df_representing, x_cols, ["date", "target"], 20)
    
    
    
    print(dict_df_representing)
     
    dtac.StoreDataframesToSqlite(dict_df_representing,"data_represented.db","replace")

    # show your findings

    # create a model and train it, visualise the results
    
    # --------------------------------------------------
    # hyperparameters
    # --------------------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ============================================================
    #  EXPERIMENT SWITCH
    # ============================================================
    
    
    
    MODEL_PATH = "models/model_best.pth" 


    # ============================================================
    # Hyperparameters
    # ============================================================
    NUM_EPOCHS = 300
    BATCH_SIZE = 64
    SEQ_LEN = 20
    LEARNING_RATE = 1e-3

    # ============================================================
    # Dataloaders
    # ============================================================
    train_loader, val_loader, test_loader = mdtr.PrepareDataloaders(
        dict_df_representing,
        x_cols,
        SEQ_LEN,
        BATCH_SIZE,
        task_type=TASK_TYPE
    )

    # ============================================================
    # Model
    # ============================================================
    model = mdtr.TradingNet(
        input_dim=len(x_cols),
        task_type=TASK_TYPE
    ).to(device)

    # ============================================================
    # Loss
    # ============================================================
    if TASK_TYPE == "classification":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # ============================================================
    # Optional label info
    # ============================================================
    if TASK_TYPE == "classification":
        mdtr.PrintLabelRatio(dict_df_representing["train"])
        mdtr.PrintLabelRatio(dict_df_representing["val"])

    # ============================================================
    # Training
    # ============================================================
    train_losses_list = []
    val_losses_list = []
    val_accs_list = []
    print(torch.cuda.is_available())
    print(next(model.parameters()).device)


    if RETRAIN:
        max_acc = 0.0
        for epoch in range(NUM_EPOCHS):

            train_loss = mdtr.TrainOneEpoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            val_loss, val_acc = mdtr.Evaluate(
                model,
                val_loader,
                criterion,
                device,
                TASK_TYPE,
                THETA
            )
            val_accs_list.append(val_acc)

            train_losses_list.append(train_loss)
            val_losses_list.append(val_loss)

            
            print(
                f"Epoch {epoch:03d} | "
                f"train loss: {train_loss:.6f} | "
                f"val loss: {val_loss:.6f} | "
                f"decision acc: {val_acc:.4f}"
            )
            
            if val_acc > max_acc and epoch>200:
                max_acc = val_acc
                torch.save(model.state_dict(), MODEL_PATH)

    else:
        print("Loading trained model...")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()

    # ============================================================
    # Evaluation / Analysis
    # ============================================================
    y_true, y_pred = mdtr.GetPredictions(model, val_loader, device)
    
    
    dtba.PlotCurves(
        {
            "train loss": train_losses_list,
        },
        xlabel="Epoch",
        ylabel="Value",
        title="Training curves ",
        img_name="Training curves1.png"
    )
    dtba.PlotCurves(
        {
            "val loss": val_losses_list
        },
        xlabel="Epoch",
        ylabel="Value",
        title="Training curves ",
        img_name="Training curves2.png"
    )
    dtba.PlotCurves(
        {
            "val decision acc": val_accs_list,
        },
        xlabel="Epoch",
        ylabel="Value",
        title="Training curves ",
        img_name="Training curves3.png"
    )
    

    y_true, y_pred = mdtr.GetPredictions(model, val_loader, device)

    if TASK_TYPE == "regression":
        y_true = mdtr.ReturnToAction(y_true, THETA)
        y_pred = mdtr.ReturnToAction(y_pred, THETA)


    dtba.PlotConfusionMatrix(y_true, y_pred)






if __name__ == "__main__":
    
    set_seed(1114)
    main()
