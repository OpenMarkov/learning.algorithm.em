/*
 * Copyright 2012 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.learning.algorithm.em;

import java.util.HashMap;
import java.util.List;

import org.openmarkov.core.action.PNEdit;
import org.openmarkov.core.exception.IncompatibleEvidenceException;
import org.openmarkov.core.exception.NormalizeNullVectorException;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.exception.UnexpectedInferenceException;
import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.io.database.CaseDatabase;
import org.openmarkov.core.model.network.EvidenceCase;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.learning.core.algorithm.LearningAlgorithm;
import org.openmarkov.learning.core.editionsgenerator.DummyEditionsGenerator;
import org.openmarkov.learning.core.util.ModelNetUse;

/**
 * Implements Expectation Maximization parametric learning algorithm
 * Maybe Structural EM will be implemented in the future 
 * @author Iñigo
 *
 */
public class EMAlgorithm extends LearningAlgorithm
{

    private static final double EPSILON = 0.01;

    public EMAlgorithm (ProbNet probNet,
                        CaseDatabase caseDatabase,
                        double alpha)
    {
        super (probNet, caseDatabase, new DummyEditionsGenerator(), alpha);
        // TODO do something with alpha parameter, e.g. initialize non-latent variables
    }

    @Override
    public void init (ModelNetUse modelNetUse)
    {
        // Nothing here
        
    }

    @Override
    public double getScore (ProbNet probNet, int[][] cases)
    {
        // Undefined for the time being, it could be the log likelihood,
        // KL-divergence or something else algorithm independent
        return 0;
    }

    @Override
    public double getScore (ProbNet probNet, int[][] cases, PNEdit edit)
    {
        // This does not make sense for the time being, as structural learning is not implemented 
        return 0;
    }


    /**
     * Parametric learning
     */
    @Override
    public ProbNet parametricLearning ()
        throws NotEnoughMemoryException,
        NormalizeNullVectorException
    {
        int[][] cases = caseDatabase.getCases ();
        List<Variable> variables = caseDatabase.getVariables ();

        //Init sigma
        List<Potential> potentials = probNet.getPotentials ();
        HashMap<Potential, TablePotential> expectedCountsMap = new HashMap<Potential, TablePotential> ();

        // TODO Init inference algorithm - Clique tree algorithm 
        InferenceAlgorithm inferenceAlgorithm = null;
        
        double lastLogLikelihood = 0.0;
        double currentLogLikelihood = 0.0;
        
        int iterations = 0;
        do
        {
            //E-step
            //For each case in the database
            for(int i=0; i < cases.length; ++i)
            {
                int[] dataCase = cases[i];
                
                EvidenceCase caseEvidence = new EvidenceCase ();
                for(int j=0; j<dataCase.length; ++j)
                {
                    Variable variable = variables.get (j);
                    try
                    {
                        caseEvidence.addFinding (probNet, variable.getName (), variable.getStateName (cases[i][j]));
                    }
                    catch (Exception e)
                    {
                        e.printStackTrace();
                    }
                }
                
                inferenceAlgorithm.setPostResolutionEvidence (caseEvidence);
                
                for(Potential potential: potentials)
                {
                    TablePotential jointProbability = null;
                    try
                    {
                        jointProbability = inferenceAlgorithm.getJointProbability (potential.getVariables ());
                        if(expectedCountsMap.containsKey (potential))
                        {
                            TablePotential sum = DiscretePotentialOperations.sum (expectedCountsMap.get (potential), jointProbability);
                            expectedCountsMap.put (potential, sum);
                        }else
                        {
                            expectedCountsMap.put (potential, jointProbability);
                        }
                    }
                    catch (IncompatibleEvidenceException | UnexpectedInferenceException e)
                    {
                        e.printStackTrace();
                    }
                    
                }
            }
            
            //M-step
            for(Potential potential : potentials)
            {
                Variable childVariable = potential.getVariables ().get (0);
                double[] theta = ((TablePotential)potential).values; 
                TablePotential expectedCounts = expectedCountsMap.get (potential);
                TablePotential expectedCountsParents = (TablePotential)DiscretePotentialOperations.marginalize (expectedCounts, childVariable);
                for(int i =0; i < theta.length; ++i)
                {
                    theta[i] = (expectedCounts.values[i] + alpha) / (expectedCountsParents.values[i/childVariable.getNumStates ()] + alpha * childVariable.getNumStates ()); 
                }
            }
            
            // Calculate new logLikelihood
            lastLogLikelihood = currentLogLikelihood;
            currentLogLikelihood = 0.0;
            for(Potential potential : potentials)
            {
                TablePotential expectedCounts = expectedCountsMap.get (potential);
                double[] theta = ((TablePotential)potential).values; 
                for(int i =0; i < theta.length; ++i)
                {
                    currentLogLikelihood += expectedCounts.values[i] * Math.log (theta[i]);
                }
                
            }
            ++iterations;

        }while(iterations  < 100 && (lastLogLikelihood - currentLogLikelihood) > EPSILON);

        
        return probNet;
    }
    
    
}
