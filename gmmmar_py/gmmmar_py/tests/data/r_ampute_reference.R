suppressMessages(library(mice))
X <- as.matrix(read.csv('X.csv', header=FALSE))
pat <- matrix(c(0,1,1,1, 1,0,0,1, 0,1,0,1), nrow=3, byrow=TRUE)
res <- c()
for (mech in c('MAR','MNAR')) for (type in c('RIGHT','MID','TAIL','LEFT')) {
 out <- c()
 for (r in 1:40) { set.seed(r); a <- ampute(X, prop=0.6, patterns=pat, freq=c(.5,.3,.2), mech=mech, type=type)
   A <- is.na(as.matrix(a$amp)); inc <- rowSums(A)>0
   out <- rbind(out, c(mean(inc), mean(A[,1]), mean(A[,2]), mean(A[,3]), mean(X[inc,4]), mean(X[!inc,4]), mean(X[inc,1]), mean(X[inc,2])))}
 res <- rbind(res, c(colMeans(out)))
}
write.csv(res, 'r_ampute_reference.csv', row.names=FALSE)
