library(pROC) 
library(PRROC)
library(dplyr)



val_set_1_y <- read.csv("pred_results/holdout_set_y.csv", header = TRUE, sep = ",")
tbl_threshold_train <- read.csv("pred_results/tbl_threshold_train.csv",header = TRUE, sep = ",")
tbl_pe_holdout <- read.csv("pred_results/tbl_holdout_point_estimates.csv",header = TRUE, sep = ",")

clf <- c("br", "mlknn", "dnn")
algo <- c("orig","mlros","mlrus","mlsol","mlsmote","mlsmoterus","mlrusmote")
sites <- c("forearm", "hip", "humerus", "vertebrae")
em <- c("macro_f1","mcc","prauc","macro_auc")


############################### Bootstrap  ###########################
B <- 1000

for(i in 1:length(clf)){
  tbl_bootstrap <- c()
  
  for(j in 1:length(algo)){
    
    path0 <- paste0("pred_results/pred_",clf[i],"_",algo[j],"_val.csv")
    tbl_temp_pred <- read.csv(path0,sep = ",", header = TRUE)
    
    macro_f1_set <- matrix(NA, nrow = B, ncol = length(sites)+1)
    mcc_set <- matrix(NA, nrow = B, ncol = length(sites)+1)
    prauc_set <- matrix(NA, nrow = B, ncol = length(sites)+1)
    auc_set <- matrix(NA, nrow = B, ncol = length(sites)+1)
    
    for(bts in 1:1000){
      set.seed(123+bts)
      id <- sample(1:nrow(val_set_1_y), size = nrow(val_set_1_y), replace = TRUE)
      id <- as.data.frame(id)
      b1 <- val_set_1_y
      b1$id <- 1:nrow(val_set_1)
      tbl_true_bts <- left_join(id,b1,by="id")
      
      b2 <- tbl_temp_pred
      b2$id <- 1:nrow(val_set_1)
      tbl_pred_bts <- left_join(id,b2,by="id")
      
      for(k in 1:length(sites)){
        y_true <- tbl_true_bts[,k+1]
        y_pred <- tbl_pred_bts[,k+1]
        
        tbl_threshold_train_sub <- tbl_threshold_train[which(tbl_threshold_train$algorithm==algo[j] & 
                                                               tbl_threshold_train$classifier==clf[i] ),]
        t <- tbl_threshold_train_sub[,k+2]
        b0 <- y_pred
        b0[which(b0 > t)] <- 1
        b0[which(b0 <= t)] <- 0
        # confusion matrix
        TN <- length(which(b0==0 & y_true==0)) # Predict 0, ground truth 0
        FN <- length(which(b0==0 & y_true==1)) # Predict 0, ground truth 1
        FP <- length(which(b0==1 & y_true==0)) # Predict 1, ground truth 0
        TP <- length(which(b0==1 & y_true==1)) # Predict 1, ground truth 1
        
        # Calculate F1-score, handle zero denominator case
        precision <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
        recall    <- ifelse((TP + FN) == 0, 0, TP / (TP + FN))
        f1 <- ifelse((precision + recall) == 0, 0, 2 * precision * recall / (precision + recall))
        macro_f1_set[bts, k] <- f1
        
        # Calculate Matthews Correlation Coefficient (MCC), handle zero denominator case
        denominator_mcc <- sqrt(as.numeric((TP + FP) * (TP + FN)) * as.numeric((TN + FP) * (TN + FN)))
        mcc <- ifelse(denominator_mcc == 0, 0, (TP * TN - FP * FN) / denominator_mcc)
        mcc_set[bts, k] <- mcc
        
        # Calculate Precision-Recall AUC (PRAUC), skip labels with only single class
        if (length(unique(y_true)) < 2) {
          prauc <- 1.0
        } else {
          prauc_obj <- pr.curve(
            scores.class0 = y_pred[y_true == 0],  # Prediction scores for negative samples
            scores.class1 = y_pred[y_true == 1],  # Prediction scores for positive samples
            curve = TRUE  # Return full PR curve data
          )
          prauc <- prauc_obj$auc.integral
        }
        prauc_set[bts,k] <- prauc
        
        # Calculate AUC values
        auc_set[bts, k] <- roc(y_true, y_pred, ci=TRUE)$auc
        
      }
      macro_f1_set[bts, length(sites)+1] <- mean(macro_f1_set[bts,1:length(sites)])
      mcc_set[bts, length(sites)+1] <- mean(mcc_set[bts,1:length(sites)])
      prauc_set[bts, length(sites)+1] <- mean(prauc_set[bts,1:length(sites)])
      auc_set[bts, length(sites)+1] <- mean(auc_set[bts,1:length(sites)])
    }
    
    algorithm <- rep(algo[j], B)
    classifier <- rep(clf[i], B)
    bootstrap_rep <- 1:B
    macro_f1_bts <- macro_f1_set[, length(sites)+1]
    mcc_bts <- mcc_set[, length(sites)+1]
    prauc_bts <- prauc_set[, length(sites)+1]
    auc_bts <- auc_set[, length(sites)+1]
    
    tbl_bootstrap_sub <- data.frame(algorithm, classifier, bootstrap_rep, macro_f1_bts, mcc_bts, prauc_bts, auc_bts)
    
    tbl_bootstrap <- rbind(tbl_bootstrap, tbl_bootstrap_sub)
    
    print(algo[j])
  }
  # View(tbl_bootstrap)
  path1 <- paste0("pred_results/tbl_bootstrap_1000_",clf[i],".csv")
  write.csv(tbl_bootstrap, file = path1, row.names = F)
}


for(i in 1:length(clf)){
  path0 <- paste0("pred_results/tbl_bootstrap_1000_",clf[i],".csv")
  tbl_bootstrap <- read.csv(path0,header = TRUE, sep = ",")
  b3 <- c()
  for(j in 1:length(algo)){
    a0 <- tbl_bootstrap %>% filter(algorithm == algo[j])
    a1 <- tbl_pe_holdout  %>% filter(algorithm == algo[j] & classifier == clf[i])
    
    b2 <- c()
    for(m in 1:length(em)){
      b0 <- quantile(a0[,m+3], probs = c(0.025, 0.975))
      b1 <- paste0(round(a1[,m+2],3), " [",round(b0[1],3),", ",round(b0[2],3),"]")
      b2 <- c(b2,b1)
    }
    b3 <- rbind(b3,b2)
  }
  colnames(b3) <- em
  row.names(b3) <- algo
  
  path1 <- paste0("pred_results/tbl_bootstrap1000_",clf[i],"_summary.csv")
  write.csv(b3, path1)
}